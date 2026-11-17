"""Metal compute shader pipeline for optical shell warp.

Renders the rounded-shell warp entirely on GPU — no CPU-side pixel copy.
SCK delivers frames as IOSurface-backed CVPixelBuffers.  We create
Metal texture views of those IOSurfaces, run the warp as a compute
shader, and present the result via CAMetalLayer.

The render loop is driven by CVDisplayLink, not the SCK frame
callback.  SCK stores the latest IOSurface atomically; the display
link callback acquires nextDrawable(), dispatches the compute
shader, and presents.  This prevents buffer pool starvation — the
SCK handler queue never blocks on drawable availability.

The warp kernel is translated from the CIWarpKernel GLSL source in
backdrop_stream.py. Geometry is parameterized by ``corner_radius_points``:
the shell is a rounded rectangle by default, and only becomes a true capsule
when the radius reaches half the shell height.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import struct
import threading
import time

from .backdrop_stream import (
    _WARP_BLEED_ZONE_FRAC,
    _WARP_CURVEBOOST_CAP,
    _WARP_CURVEBOOST_MAG_SCALE,
    _WARP_CURVEBOOST_RING_CAP,
    _WARP_CURVEBOOST_RING_DIVISOR,
    _WARP_EXTERIOR_MAG_DECAY,
    _WARP_REMAP_BASE_EXP_FLOOR,
    _WARP_REMAP_BASE_EXP_SCALE,
    _WARP_REMAP_RIM_EXP,
    _WARP_SPINE_PROXIMITY_BOOST,
    _WARP_X_SQUEEZE,
    _WARP_Y_SQUEEZE,
)

logger = logging.getLogger(__name__)

# Metal is the product-authoritative optical-shell renderer during visual tuning.
# Keep these visual constants local so fallback/backdrop changes do not silently
# retune the Metal path.
_WARP_CENTER_FLOOR = 0.94
_WARP_FIELD_EXPONENT = 0.25
_WARP_EXTERIOR_MAG_STRENGTH = 0.3

# Metal-only sampling constants.
_WARP_ALIAS_MIP_BIAS_DEADZONE = 0.12
_WARP_ALIAS_MIP_BIAS_SCALE = 1.35
_WARP_ALIAS_MIP_BIAS_MAX = 2.0
_WARP_EXTERIOR_MIX_WIDTH_POINTS = 40.0

_TEMPORAL_BLEND_FACTOR = 0.25  # EMA blend: 25% new frame, 75% accumulator


def _present_drawable(command_buffer, drawable, on_completed=None):
    if on_completed is not None:
        from .presentation_timing import _attach_native_object_handler
        def completed(buffer):
            try:
                on_completed(int(buffer.status()) == 4)  # MTLCommandBufferStatusCompleted
            except Exception:
                logger.debug("Warp completion callback failed", exc_info=True)
        _attach_native_object_handler(command_buffer, "addCompletedHandler:", completed)
    command_buffer.presentDrawable_(drawable)
    command_buffer.commit()


def _warp_alias_mip_bias(scale_x: float, scale_y: float) -> float:
    """Return extra mip bias for strongly deformed warp regions.

    Small departures from identity should stay crisp. Once the warp stretches
    or compresses by a noticeable fraction of an octave, add a controlled mip
    bias so high-frequency source content does not alias into hard stair-steps.
    """
    sx = max(abs(float(scale_x)), 1e-4)
    sy = max(abs(float(scale_y)), 1e-4)
    warp_octaves = max(abs(math.log2(sx)), abs(math.log2(sy)))
    if warp_octaves <= _WARP_ALIAS_MIP_BIAS_DEADZONE:
        return 0.0
    bias = (warp_octaves - _WARP_ALIAS_MIP_BIAS_DEADZONE) * _WARP_ALIAS_MIP_BIAS_SCALE
    return min(bias, _WARP_ALIAS_MIP_BIAS_MAX)


def _shell_bleed_zone_frac(shell_config: dict) -> float:
    return max(float(shell_config.get("bleed_zone_frac", _WARP_BLEED_ZONE_FRAC)), 0.0)


def _shell_corner_radius(shell_config: dict[str, float]) -> float:
    rect_w = float(shell_config.get("content_width_points", 1.0))
    rect_h = float(shell_config.get("content_height_points", 1.0))
    half_w = max(rect_w * 0.5, 1.0)
    half_h = max(rect_h * 0.5, 1.0)
    configured = float(shell_config.get("corner_radius_points", half_h))
    if configured > 0.0:
        return max(min(configured, half_h), 1.0)
    return max(min(half_h, half_w * 0.35), 1.0)


def _shell_x_squeeze(shell_config: dict[str, float]) -> float:
    return float(shell_config.get("x_squeeze", _WARP_X_SQUEEZE))


def _shell_y_squeeze(shell_config: dict[str, float]) -> float:
    return float(shell_config.get("y_squeeze", _WARP_Y_SQUEEZE))


def _shell_mip_blur_strength(shell_config: dict[str, float]) -> float:
    return min(max(float(shell_config.get("mip_blur_strength", 1.0)), 0.0), 1.0)


def _shell_needs_mip_texture(shell_config: dict[str, float]) -> bool:
    return _shell_mip_blur_strength(shell_config) > 1e-6


def _warp_exterior_mix_weight(capsule_sdf: float, mix_width_points: float) -> float:
    width = max(float(mix_width_points), 1e-6)
    x = min(max(float(capsule_sdf) / width, 0.0), 1.0)
    smooth = x * x * (3.0 - 2.0 * x)
    t = 1.0 - smooth
    return t * t


def _warp_dispatch_box(width: float, height: float, shell_config: dict[str, float]) -> tuple[int, int, int, int]:
    cx = float(shell_config.get("center_x", width * 0.5))
    cy = float(shell_config.get("center_y", height * 0.5))
    rect_w = float(shell_config.get("content_width_points", width))
    rect_h = float(shell_config.get("content_height_points", height))
    capsule_r = _shell_corner_radius(shell_config)
    if float(shell_config.get("gpu_material_enabled", 0.0)) >= 0.5:
        material_w = float(shell_config.get("gpu_material_base_width_points", rect_w))
        material_base_h = float(shell_config.get("gpu_material_base_height_points", rect_h))
        material_h = material_base_h * min(max(float(shell_config.get("gpu_material_height_frac", 1.0)), 0.0), 1.0)
        if bool(shell_config.get("clip_captured_carrier_to_shell", False)):
            material_h = material_base_h
        rect_w = max(rect_w, material_w)
        rect_h = max(rect_h, material_h)
        capsule_r = max(
            capsule_r,
            min(
                float(shell_config.get("gpu_material_base_corner_radius_points", capsule_r)),
                max(rect_h * 0.5, 1.0),
            ),
        )
    bleed = capsule_r * _shell_bleed_zone_frac(shell_config)
    box_x0 = max(int(cx - rect_w * 0.5 - bleed), 0)
    box_y0 = max(int(cy - rect_h * 0.5 - bleed), 0)
    box_x1 = min(int(cx + rect_w * 0.5 + bleed) + 1, int(width))
    box_y1 = min(int(cy + rect_h * 0.5 + bleed) + 1, int(height))
    return box_x0, box_y0, box_x1, box_y1


def _metal_shader_source() -> str:
    return f"""
#include <metal_stdlib>
using namespace metal;

struct WarpParams {{
    float width;
    float height;
    float rectWidth;
    float rectHeight;
    float cornerRadius;
    float coreMagnification;
    float bandWidth;
    float tailWidth;
    float ringAmplitudePoints;
    float tailAmplitudePoints;
    float centerX;      // shell center X in pixels (0 = use width/2)
    float centerY;      // shell center Y in pixels (0 = use height/2)
    float gridOffsetX;  // dispatch grid origin X (for bounding-box dispatch)
    float gridOffsetY;  // dispatch grid origin Y
    float temporalBlend; // EMA blend factor (0 = keep previous, 1 = fully new)
    float minBrightness; // floor for interior pixel luminance (0 = no floor)
    float bleedZoneFrac; // exterior warp cutoff relative to shell corner radius
    float exteriorMixWidth; // width of the exterior onset band in pixels
    float xSqueeze;
    float ySqueeze;
    float mipBlurStrength; // 0 = crisp level-0 sampling, 1 = material blur LOD
    float warpMode; // 0 = material shell, 1 = seam-tension scar
    float scarAmount; // signed: positive pinches inward, negative rebounds outward
    float scarSeamLengthFrac; // normalized half-length before horizontal falloff
    float scarSeamThicknessFrac; // normalized vertical falloff thickness
    float scarSeamFocusFrac; // normalized near-seam focus width
    float scarVerticalGrip; // vertical pinch strength for seam scar
    float scarHorizontalGrip; // side pinch strength for seam scar
    float scarAxisRotation; // 0 = horizontal seam field, 1 = 90-degree rotated field
    float gpuMaterialEnabled; // 1 = compose shell fill/ridge material in shader
    float gpuMaterialBrightness; // live sampled background brightness for material choice
    float gpuMaterialOpacity; // pulse/entrance opacity multiplier for shell material
    float gpuMaterialFeather; // exterior fill feather in pixels
    float gpuMaterialFillOverscan; // body inflation for fill SDF in pixels
    float gpuMaterialBaseWidth; // stable final material width in pixels
    float gpuMaterialBaseHeight; // stable final material height in pixels
    float gpuMaterialBaseCornerRadius; // stable final material corner radius in pixels
    float gpuMaterialHeightFrac; // 0..1 vertical reveal of the final material field
    float gpuMaterialTextContrastBias; // finite text contrast basis signal
    float gpuMaterialRidgeEmphasis; // finite ridge emphasis signal
    float clipCapturedCarrierToShell; // suppress captured WebView source plate outside shell body
    float accumUsesScreenCoords; // 1 when accum textures are full-frame shared multipass surfaces
}};

float sdStadium(float2 p, float spineHalfX, float spineHalfY, float radius) {{
    float dx = max(abs(p.x) - spineHalfX, 0.0f);
    float dy = max(abs(p.y) - spineHalfY, 0.0f);
    return length(float2(dx, dy)) - radius;
}}

float depthRemap(float inside01, float curveBoost) {{
    float x = clamp(inside01, 0.0f, 1.0f);
    float baseExp = max(1.0f - curveBoost * {_WARP_REMAP_BASE_EXP_SCALE}f, {_WARP_REMAP_BASE_EXP_FLOOR}f);
    float rimExp = mix({_WARP_REMAP_RIM_EXP}f, 1.0f, 1.0f - curveBoost);
    float exponent = mix(baseExp, rimExp, x * x);
    return pow(x, exponent);
}}

float shellMaterialChoiceForBrightness(float brightness) {{
    float t = clamp((clamp(brightness, 0.0f, 1.0f) - 0.45f) * 6.0f + 0.5f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}}

float3 shellMaterialColorForBrightness(float brightness, float textContrastBias) {{
    float choice = shellMaterialChoiceForBrightness(brightness);
    float contrast = clamp(textContrastBias, 0.0f, 1.0f);
    float3 darkBackgroundFill = mix(float3(0.42f, 0.43f, 0.46f), float3(0.56f, 0.57f, 0.60f), contrast);
    float3 lightBackgroundFill = mix(float3(0.065f, 0.065f, 0.075f), float3(0.025f, 0.025f, 0.032f), contrast);
    return mix(darkBackgroundFill, lightBackgroundFill, choice);
}}

float shellMaterialAlphaForSdf(float2 p, constant WarpParams& params) {{
    float opacity = clamp(params.gpuMaterialOpacity, 0.0f, 1.0f);
    if (opacity <= 0.0f) return 0.0f;

    float baseWidth = max(params.gpuMaterialBaseWidth, params.rectWidth);
    float baseHeight = max(params.gpuMaterialBaseHeight, params.rectHeight);
    float baseRadius = params.gpuMaterialBaseCornerRadius > 0.0f
        ? min(params.gpuMaterialBaseCornerRadius, baseHeight * 0.5f)
        : min(baseHeight * 0.5f, baseWidth * 0.175f);
    baseRadius = max(baseRadius, 1.0f);
    float heightFrac = clamp(params.gpuMaterialHeightFrac, 0.0f, 1.0f);
    float revealHeight = max(baseHeight * heightFrac, 1.0f);
    if (abs(p.y) > revealHeight * 0.5f) {{
        return 0.0f;
    }}
    float baseSdf = sdStadium(
        p,
        max(baseWidth * 0.5f - baseRadius, 0.0f),
        max(baseHeight * 0.5f - baseRadius, 0.0f),
        baseRadius
    );
    float fillSdf = baseSdf - max(params.gpuMaterialFillOverscan, 0.0f);
    float feather = max(params.gpuMaterialFeather, 1.0f);
    float materialScale = max(feather / 140.0f, 1.0f);
    if (fillSdf <= 0.0f) {{
        float insideD = max(-fillSdf, 0.0f);
        float ridgeScale = mix(0.75f, 1.35f, clamp(params.gpuMaterialRidgeEmphasis, 0.0f, 1.0f));
        float edgeRidge = exp(-pow(insideD / max(1.5f * materialScale, 1e-6f), 2.0f)) * ridgeScale;
        float rawInterior = exp(sqrt(abs(fillSdf) / max(2.0f * materialScale, 1e-6f)) * -1.0f);
        float interiorFloor = 0.72f;
        float interior = clamp(interiorFloor + (1.0f - interiorFloor) * rawInterior + edgeRidge * 0.50f, 0.0f, 1.0f);
        return clamp(interior * opacity, 0.0f, 1.0f);
    }}

    float sigma = feather / 3.0f;
    float exterior = exp(-0.5f * pow(fillSdf / max(sigma, 1e-6f), 2.0f));
    float extT = clamp(fillSdf / feather, 0.0f, 1.0f);
    float exteriorTail = exterior * (0.13f * exp(-pow(extT / 0.30f, 1.5f)) + 0.007f);
    return clamp(exteriorTail * opacity, 0.0f, 1.0f);
}}

float4 composeShellMaterial(float4 warpedColor, float2 p, constant WarpParams& params) {{
    if (params.gpuMaterialEnabled < 0.5f || params.warpMode > 0.5f) {{
        return warpedColor;
    }}
    float alpha = shellMaterialAlphaForSdf(p, params);
    if (alpha <= 0.0f) return warpedColor;
    float3 materialColor = shellMaterialColorForBrightness(
        params.gpuMaterialBrightness,
        params.gpuMaterialTextContrastBias
    );
    return float4(mix(warpedColor.rgb, materialColor, alpha), warpedColor.a);
}}

float2 carrierPlateEscapeSample(
    float2 d,
    float2 c,
    float2 p,
    float2 halfRect,
    constant WarpParams& params
) {{
    float margin = max(max(params.cornerRadius, params.exteriorMixWidth), 12.0f);
    float2 escaped = p;
    float dx = halfRect.x - abs(p.x);
    float dy = halfRect.y - abs(p.y);
    if (dx < dy) {{
        escaped.x = (p.x >= 0.0f ? 1.0f : -1.0f) * (halfRect.x + margin);
    }} else {{
        escaped.y = (p.y >= 0.0f ? 1.0f : -1.0f) * (halfRect.y + margin);
    }}
    return clamp(c + escaped, float2(0.5f), float2(params.width - 0.5f, params.height - 0.5f));
}}

constexpr sampler bilinearSampler(
    coord::pixel,
    address::clamp_to_edge,
    filter::linear
);

constexpr sampler mipSampler(
    coord::normalized,
    address::clamp_to_edge,
    filter::linear,
    mip_filter::linear
);

kernel void opticalShellWarp(
    texture2d<float, access::sample> inTexture [[texture(0)]],
    texture2d<float, access::write> outTexture [[texture(1)]],
    texture2d<float, access::read> accumIn [[texture(2)]],
    texture2d<float, access::write> accumOut [[texture(3)]],
    constant WarpParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {{
    // Map dispatch gid to screen pixel via grid offset
    uint2 pixel = uint2(gid.x + (uint)params.gridOffsetX, gid.y + (uint)params.gridOffsetY);
    if (pixel.x >= (uint)params.width || pixel.y >= (uint)params.height) return;

    float2 d = float2(pixel.x, pixel.y) + 0.5f;
    uint2 accumPixel = params.accumUsesScreenCoords > 0.5f ? pixel : gid;
    float2 c = float2(
        params.centerX > 0.0f ? params.centerX : params.width * 0.5f,
        params.centerY > 0.0f ? params.centerY : params.height * 0.5f
    );
    float2 p = d - c;
    float2 halfRect = float2(params.rectWidth * 0.5f, params.rectHeight * 0.5f);
    float capsuleRadius = params.cornerRadius > 0.0f
        ? min(params.cornerRadius, halfRect.y)
        : min(halfRect.y, halfRect.x * 0.35f);
    capsuleRadius = max(capsuleRadius, 1.0f);
    float spineHalfX = max(halfRect.x - capsuleRadius, 0.0f);
    float spineHalfY = max(halfRect.y - capsuleRadius, 0.0f);

    float capsuleSdf = sdStadium(p, spineHalfX, spineHalfY, capsuleRadius);
    bool clipCapturedCarrier = params.clipCapturedCarrierToShell > 0.5f;
    bool insideCarrierRect = abs(p.x) <= halfRect.x && abs(p.y) <= halfRect.y;
    float carrierPlateWidth = clipCapturedCarrier ? max(params.gpuMaterialBaseWidth, params.rectWidth) : params.rectWidth;
    float carrierPlateHeight = clipCapturedCarrier ? max(params.gpuMaterialBaseHeight, params.rectHeight) : params.rectHeight;
    float2 carrierPlateHalfRect = float2(carrierPlateWidth * 0.5f, carrierPlateHeight * 0.5f);
    float carrierPlateRadius = params.gpuMaterialBaseCornerRadius > 0.0f
        ? min(params.gpuMaterialBaseCornerRadius, carrierPlateHalfRect.y)
        : capsuleRadius;
    carrierPlateRadius = max(carrierPlateRadius, 1.0f);
    float carrierPlateSpineHalfX = max(carrierPlateHalfRect.x - carrierPlateRadius, 0.0f);
    float carrierPlateSpineHalfY = max(carrierPlateHalfRect.y - carrierPlateRadius, 0.0f);
    bool insideCarrierPlateRect = abs(p.x) <= carrierPlateHalfRect.x && abs(p.y) <= carrierPlateHalfRect.y;

    float bleedZone = capsuleRadius * max(params.bleedZoneFrac, 0.0f);
    if (capsuleSdf > bleedZone) {{
        // Outside warp zone: pass through unwarped content.
        float2 passthroughSample = d;
        if (clipCapturedCarrier && insideCarrierPlateRect) {{
            // Captured WebView carriers live in the same SCK source as the
            // background. Outside the optical body, suppress raw captured
            // carrier pixels outside the optical body by sampling just past
            // the carrier plate instead of showing its rectangular corner.
            passthroughSample = carrierPlateEscapeSample(d, c, p, carrierPlateHalfRect, params);
        }}
        outTexture.write(inTexture.sample(bilinearSampler, passthroughSample), pixel);
        return;
    }}

    float carrierInteriorInset = max(params.bandWidth + params.tailWidth, 10.0f);
    bool capturedCarrierPayloadPassthrough =
        clipCapturedCarrier && insideCarrierRect && capsuleSdf < -carrierInteriorInset;
    if (capturedCarrierPayloadPassthrough) {{
        // Some carriers may explicitly opt into captured-payload passthrough.
        // Preserve their deep interior pixels; the optical field only owns the
        // exterior pressure band around that captured body.
        float4 carrierPayloadColor = inTexture.sample(bilinearSampler, d);
        accumOut.write(carrierPayloadColor, accumPixel);
        outTexture.write(carrierPayloadColor, pixel);
        return;
    }}

    float scaleX = 1.0f;
    float scaleY = 1.0f;
    float2 result = d;
    if (params.warpMode > 2.5f) {{
        // Mirrored seam lip: evaluate one side of the slit with folded
        // coordinates, then unfold it across the horizontal seam. This makes
        // the centerline a real crease: both halves meet positionally while
        // their vertical derivatives oppose each other.
        float foldedY = abs(p.y);
        float side = p.y < 0.0f ? -1.0f : 1.0f;
        float2 rotatedFoldedP = float2(foldedY, p.x);
        float2 rotatedExtent = max(float2(halfRect.y, halfRect.x), float2(1.0f, 1.0f));
        float x01 = clamp(abs(rotatedFoldedP.x) / rotatedExtent.x, 0.0f, 1.0f);
        float y01 = clamp(abs(rotatedFoldedP.y) / rotatedExtent.y, 0.0f, 1.0f);
        float lengthFrac = clamp(params.scarSeamLengthFrac, 0.05f, 1.0f);
        float thicknessFrac = clamp(params.scarSeamThicknessFrac, 0.01f, 1.5f);
        float focusFrac = clamp(params.scarSeamFocusFrac, 0.01f, 1.0f);
        float xFalloff = 1.0f - smoothstep(lengthFrac, 1.0f, x01);
        float yFalloff = exp(-y01 / thicknessFrac);
        float seamFocus = exp(-y01 / focusFrac);
        float sideFocus = 1.0f - smoothstep(0.0f, min(lengthFrac + 0.12f, 1.0f), x01);
        float field = xFalloff * yFalloff;
        float amount = clamp(params.scarAmount, -2.0f, 2.0f);
        float verticalGrip = max(params.scarVerticalGrip, 0.0f) * (0.25f + 0.75f * seamFocus);
        float horizontalGrip = max(params.scarHorizontalGrip, 0.0f) * sideFocus * (0.25f + 0.75f * seamFocus);
        float2 rotatedDisplacement = -rotatedFoldedP * float2(horizontalGrip, verticalGrip) * amount * field;
        float2 foldedDisplacement = float2(rotatedDisplacement.y, rotatedDisplacement.x);
        float2 displacement = float2(foldedDisplacement.x, side * foldedDisplacement.y);
        result = d + displacement;
        scaleX = 1.0f - verticalGrip * amount * field;
        scaleY = 1.0f - horizontalGrip * amount * field;
    }} else if (params.warpMode > 1.5f) {{
        // Radial scar: the post-close underdamped ringdown after the seam has
        // vanished. This deliberately avoids the material-shell fisheye and
        // mip blur path so the screen stays readable while the surface relaxes.
        float radius = max(min(halfRect.x, halfRect.y), 1.0f);
        float r01 = clamp(length(p) / radius, 0.0f, 1.0f);
        // Exponential falloff gives a tornado/funnel core with no visible
        // outer shoulder; the large radius only carries a faint asymptotic tail.
        float field = exp(-6.5f * r01);
        float centerFocus = exp(-8.0f * r01);
        float amount = clamp(params.scarAmount, -2.0f, 2.0f);
        float grip = mix(0.050f, 0.18f, centerFocus);
        float2 displacement = p * grip * amount * field;
        result = d + displacement;
        scaleX = 1.0f + grip * amount * field;
        scaleY = scaleX;
    }} else if (params.warpMode > 0.5f) {{
        // Seam-tension scar: a dismiss-only displacement field, not the
        // material-shell fisheye. Positive scarAmount makes content appear to
        // pinch toward the sealed horizontal seam; negative amount rebounds it
        // outward before settling.
        float lengthFrac = clamp(params.scarSeamLengthFrac, 0.05f, 1.0f);
        float thicknessFrac = clamp(params.scarSeamThicknessFrac, 0.01f, 1.5f);
        float focusFrac = clamp(params.scarSeamFocusFrac, 0.01f, 1.0f);
        float amount = clamp(params.scarAmount, -2.0f, 2.0f);
        float axisRotation = clamp(params.scarAxisRotation, 0.0f, 1.0f);

        float2 normalExtent = max(halfRect, float2(1.0f, 1.0f));
        float normalX01 = clamp(abs(p.x) / normalExtent.x, 0.0f, 1.0f);
        float normalY01 = clamp(abs(p.y) / normalExtent.y, 0.0f, 1.0f);
        float normalXFalloff = 1.0f - smoothstep(lengthFrac, 1.0f, normalX01);
        float normalYFalloff = exp(-normalY01 / thicknessFrac);
        float normalField = normalXFalloff * normalYFalloff;
        float normalSeamFocus = exp(-normalY01 / focusFrac);
        float normalSideFocus = 1.0f - smoothstep(0.0f, min(lengthFrac + 0.12f, 1.0f), normalX01);
        float normalVerticalGrip = max(params.scarVerticalGrip, 0.0f) * (0.25f + 0.75f * normalSeamFocus);
        float normalHorizontalGrip = max(params.scarHorizontalGrip, 0.0f) * normalSideFocus * (0.25f + 0.75f * normalSeamFocus);
        float2 normalDisplacement = -p * float2(normalHorizontalGrip, normalVerticalGrip) * amount * normalField;

        float2 rotatedP = float2(p.y, p.x);
        float2 rotatedExtent = max(float2(halfRect.y, halfRect.x), float2(1.0f, 1.0f));
        float rotatedX01 = clamp(abs(rotatedP.x) / rotatedExtent.x, 0.0f, 1.0f);
        float rotatedY01 = clamp(abs(rotatedP.y) / rotatedExtent.y, 0.0f, 1.0f);
        float rotatedXFalloff = 1.0f - smoothstep(lengthFrac, 1.0f, rotatedX01);
        float rotatedYFalloff = exp(-rotatedY01 / thicknessFrac);
        float rotatedField = rotatedXFalloff * rotatedYFalloff;
        float rotatedSeamFocus = exp(-rotatedY01 / focusFrac);
        float rotatedSideFocus = 1.0f - smoothstep(0.0f, min(lengthFrac + 0.12f, 1.0f), rotatedX01);
        float rotatedVerticalGrip = max(params.scarVerticalGrip, 0.0f) * (0.25f + 0.75f * rotatedSeamFocus);
        float rotatedHorizontalGrip = max(params.scarHorizontalGrip, 0.0f) * rotatedSideFocus * (0.25f + 0.75f * rotatedSeamFocus);
        float2 rotatedQDisplacement = -rotatedP * float2(rotatedHorizontalGrip, rotatedVerticalGrip) * amount * rotatedField;
        float2 rotatedDisplacement = float2(rotatedQDisplacement.y, rotatedQDisplacement.x);

        // Positive seam scar samples toward the seam rather than reusing the
        // material shell's outward bulge. The rotated path lets the tuner test
        // the same squeeze family sideways, which better matches a sealed slit.
        float2 displacement = mix(normalDisplacement, rotatedDisplacement, axisRotation);
        result = d + displacement;
        float2 scaleDisplacement = mix(
            float2(normalHorizontalGrip * normalField, normalVerticalGrip * normalField),
            float2(rotatedVerticalGrip * rotatedField, rotatedHorizontalGrip * rotatedField),
            axisRotation
        );
        scaleX = 1.0f - scaleDisplacement.x * amount;
        scaleY = 1.0f - scaleDisplacement.y * amount;
    }} else {{
    float curveBoost = min(
        {_WARP_CURVEBOOST_CAP}f,
        max(0.0f, (params.coreMagnification - 1.0f) * {_WARP_CURVEBOOST_MAG_SCALE}f)
            + min(params.ringAmplitudePoints / {_WARP_CURVEBOOST_RING_DIVISOR}f, {_WARP_CURVEBOOST_RING_CAP}f)
    );

    float distFromTip = max(spineHalfX - abs(p.x), 0.0f);
    float spineProximity = spineHalfX > 0.0f ? distFromTip / spineHalfX : 0.0f;

    float rawField = clamp(1.0f + capsuleSdf / capsuleRadius, 0.0f, 1.0f);
    float localFloor = {_WARP_CENTER_FLOOR}f / (1.0f + spineProximity * {_WARP_SPINE_PROXIMITY_BOOST}f);
    float field01 = mix(localFloor, 1.0f, pow(rawField, {_WARP_FIELD_EXPONENT}f));
    float sourceField01 = 1.0f - depthRemap(1.0f - field01, curveBoost);
    float scale = sourceField01 / field01;

    scaleX = pow(max(scale, 0.0f), params.xSqueeze);
    scaleY = pow(max(scale, 0.0f), params.ySqueeze);
    float2 warped = c + p * float2(scaleX, scaleY);

    result = warped;
    if (capsuleSdf > 0.0f) {{
        // Exterior: blend toward boundary warp scale
        float probeRaw = clamp(1.0f - 0.15f, 0.0f, 1.0f);
        float probeField = mix(localFloor, 1.0f, pow(probeRaw, {_WARP_FIELD_EXPONENT}f));
        float probeSource = 1.0f - depthRemap(1.0f - probeField, curveBoost);
        float probeScale = probeSource / probeField;
        float probeSX = pow(max(probeScale, 0.0f), params.xSqueeze);
        float probeSY = pow(max(probeScale, 0.0f), params.ySqueeze);

        float t = 1.0f - smoothstep(0.0f, max(params.exteriorMixWidth, 1.0f), capsuleSdf);
        t = t * t;
        float2 boundaryWarped = c + p * float2(probeSX, probeSY);
        result = mix(d, boundaryWarped, t * 0.50f);
    }}
    }}
    result = clamp(result, float2(0.0f), float2(params.width, params.height));
    if (clipCapturedCarrier) {{
        float2 sourceP = result - c;
        bool sourceInsideCarrierPlateRect =
            abs(sourceP.x) <= carrierPlateHalfRect.x && abs(sourceP.y) <= carrierPlateHalfRect.y;
        float sourceCarrierPlateSdf = sdStadium(
            sourceP,
            carrierPlateSpineHalfX,
            carrierPlateSpineHalfY,
            carrierPlateRadius
        );
        if (sourceInsideCarrierPlateRect && sourceCarrierPlateSdf > 0.0f) {{
            result = carrierPlateEscapeSample(result, c, sourceP, carrierPlateHalfRect, params);
        }}
    }}

    // Depth-dependent blur via mipmap LOD.
    // The warp shell is inflated by capsuleRadius beyond the fill boundary,
    // so blur should only start ramping once we're past that inflation zone
    // (i.e., inside the visible rounded shell).
    // Three concentric zones follow the capsule SDF (rounded rectangle):
    //   Outer band (~2mm): intentional gradient from crisp warp to flat interior.
    //     Mip ramps from 0→max with ease-in/ease-out, and the sampled color
    //     lerps toward the flat interior average.
    //   Interior (everything past the band): flat average color from max mip.
    //
    // The band width is narrow and the easing makes it read as a designed
    // material edge rather than an artifact of the blur kernel.
    // Crisp warp margin: ~1mm of un-blurred warped backdrop inside
    // the capsule boundary before the mip band begins.
    float crispMarginPixels = 6.0f;
    float pixelsInside = max(-capsuleSdf - crispMarginPixels, 0.0f);
    float bandPixels = max(params.bandWidth * 0.8f, 8.0f);
    float bandT = clamp(pixelsInside / bandPixels, 0.0f, 1.0f);
    // Ease-in / ease-out for the band transition
    float easedT = bandT * bandT * bandT * (bandT * (bandT * 6.0f - 15.0f) + 10.0f);

    float warpAliasOctaves = max(
        abs(log2(max(abs(scaleX), 1e-4f))),
        abs(log2(max(abs(scaleY), 1e-4f)))
    );
    float warpAliasBias = clamp(
        (warpAliasOctaves - {_WARP_ALIAS_MIP_BIAS_DEADZONE}f) * {_WARP_ALIAS_MIP_BIAS_SCALE}f,
        0.0f,
        {_WARP_ALIAS_MIP_BIAS_MAX}f
    );

    // In the band: mip ramps from 0 (at the edge) toward a medium level.
    // Past the band: jump to max mip (flat average).
    float bandMipLod = easedT * 4.0f + warpAliasBias;
    float maxMipLod = 6.0f;
    float mipLod = (bandT < 1.0f)
        ? clamp(bandMipLod, 0.0f, maxMipLod)
        : maxMipLod;
    mipLod *= clamp(params.mipBlurStrength, 0.0f, 1.0f);

    float2 samplePt = clamp(result, float2(0.5f), float2(params.width - 0.5f, params.height - 0.5f));
    float2 normPt = samplePt / float2(params.width, params.height);

    // Sample at the computed mip level
    float4 bandColor;
    if (mipLod < 0.1f) {{
        bandColor = inTexture.sample(bilinearSampler, samplePt);
    }} else {{
        bandColor = inTexture.sample(mipSampler, normPt, level(mipLod));
    }}

    // Sample the flat interior average (max mip — one cached texel)
    float4 flatColor = inTexture.sample(mipSampler, normPt, level(maxMipLod));

    // In the band, lerp from the mipped sample toward the flat average.
    // At the outer edge (easedT=0): pure crisp warped sample.
    // At the inner edge (easedT=1): pure flat average.
    // Past the band: flat average only.
    float4 warpedColor = mix(bandColor, flatColor, easedT);

    // Temporal accumulation: EMA blend tied to blur depth.
    // High mip LOD (deep interior) = heavy temporal smoothing.
    // Low/zero mip LOD (near boundary) = almost no temporal.
    // Exterior = no temporal at all (pass through).
    if (capsuleSdf <= 0.0f) {{
        // Interior: temporal weight scales with mip LOD (blur depth).
        // mipLod 0 (rim, no blur) → weight 1.0 (no temporal).
        // mipLod 6 (deep interior, max blur) → weight = params.temporalBlend.
        float mipFrac = clamp(mipLod / 6.0f, 0.0f, 1.0f);
        float temporalWeight = mix(1.0f, params.temporalBlend, mipFrac);
        float4 prev = accumIn.read(accumPixel);
        float4 blended = mix(prev, warpedColor, temporalWeight);
        accumOut.write(blended, accumPixel);
        warpedColor = composeShellMaterial(blended, p, params);
        outTexture.write(warpedColor, pixel);
    }} else {{
        // Exterior: no temporal smoothing — fully responsive.
        accumOut.write(warpedColor, accumPixel);
        warpedColor = composeShellMaterial(warpedColor, p, params);
        outTexture.write(warpedColor, pixel);
    }}
}}
"""


def _create_metal_buffer(device, data: bytes):
    """Create a Metal buffer from bytes, working around PyObjC bridging issues."""
    try:
        return device.newBufferWithBytes_length_options_(data, len(data), 0)
    except (ValueError, TypeError):
        pass
    # Fallback: use newBufferWithLength then copy
    try:
        buf = device.newBufferWithLength_options_(len(data), 0)
        if buf is None:
            return None
        # Copy data into the buffer via ctypes
        contents_ptr = buf.contents()
        if contents_ptr is None:
            return None
        ctypes.memmove(contents_ptr, data, len(data))
        return buf
    except Exception:
        logger.debug("_create_metal_buffer fallback failed", exc_info=True)
        return None


_WARP_PARAMS_FORMAT = "42f"
_WARP_PARAMS_SIZE = struct.calcsize(_WARP_PARAMS_FORMAT)


def _diagnostic_pixels(width, height) -> int:
    return max(int(width), 0) * max(int(height), 0)


def _pack_warp_params(width, height, shell_config, grid_offset_x=0.0, grid_offset_y=0.0):
    """Pack WarpParams struct for the Metal compute shader."""
    return struct.pack(
        _WARP_PARAMS_FORMAT,
        float(width),
        float(height),
        float(shell_config.get("content_width_points", width)),
        float(shell_config.get("content_height_points", height)),
        float(shell_config.get("corner_radius_points", 16.0)),
        float(shell_config.get("core_magnification", 1.0)),
        float(shell_config.get("band_width_points", 12.0)),
        float(shell_config.get("tail_width_points", 9.0)),
        float(shell_config.get("ring_amplitude_points", 12.0)),
        float(shell_config.get("tail_amplitude_points", 4.0)),
        float(shell_config.get("center_x", 0.0)),
        float(shell_config.get("center_y", 0.0)),
        float(grid_offset_x),
        float(grid_offset_y),
        float(shell_config.get("temporal_blend", _TEMPORAL_BLEND_FACTOR)),
        float(shell_config.get("min_brightness", 0.0)),
        _shell_bleed_zone_frac(shell_config),
        float(shell_config.get("exterior_mix_width_points", _WARP_EXTERIOR_MIX_WIDTH_POINTS)),
        _shell_x_squeeze(shell_config),
        _shell_y_squeeze(shell_config),
        float(shell_config.get("mip_blur_strength", 1.0)),
        float(shell_config.get("warp_mode", 0.0)),
        float(shell_config.get("scar_amount", 0.0)),
        float(shell_config.get("scar_seam_length_frac", 0.70)),
        float(shell_config.get("scar_seam_thickness_frac", 0.15)),
        float(shell_config.get("scar_seam_focus_frac", 0.34)),
        float(shell_config.get("scar_vertical_grip", 0.20)),
        float(shell_config.get("scar_horizontal_grip", 0.07)),
        float(shell_config.get("scar_axis_rotation", 0.0)),
        float(shell_config.get("gpu_material_enabled", 0.0)),
        float(shell_config.get("gpu_material_brightness", shell_config.get("initial_brightness", 0.5))),
        float(shell_config.get("gpu_material_opacity", 1.0)),
        float(shell_config.get("gpu_material_feather_points", 0.0)),
        float(shell_config.get("gpu_material_fill_overscan_points", 0.0)),
        float(shell_config.get("gpu_material_base_width_points", shell_config.get("content_width_points", width))),
        float(shell_config.get("gpu_material_base_height_points", shell_config.get("content_height_points", height))),
        float(shell_config.get("gpu_material_base_corner_radius_points", shell_config.get("corner_radius_points", 16.0))),
        float(shell_config.get("gpu_material_height_frac", 1.0)),
        float(shell_config.get("gpu_material_text_contrast_bias", 0.5)),
        float(shell_config.get("gpu_material_ridge_emphasis", 0.5)),
        1.0 if bool(shell_config.get("clip_captured_carrier_to_shell", False)) else 0.0,
        1.0 if bool(shell_config.get("accum_uses_screen_coords", False)) else 0.0,
    )


class MetalWarpPipeline:
    """GPU-only warp pipeline using Metal compute shaders."""

    def __init__(self):
        try:
            import objc
            from Foundation import NSBundle
        except Exception as exc:
            raise RuntimeError("Metal warp requires PyObjC") from exc

        metal_bundle = NSBundle.bundleWithPath_("/System/Library/Frameworks/Metal.framework")
        objc.loadBundleFunctions(
            metal_bundle, globals(), [("MTLCreateSystemDefaultDevice", b"@")]
        )
        self._device = MTLCreateSystemDefaultDevice()
        if self._device is None:
            raise RuntimeError("No Metal device")

        self._command_queue = self._device.newCommandQueue()
        if self._command_queue is None:
            raise RuntimeError("Failed to create Metal command queue")

        # Compile shader
        source = _metal_shader_source()
        result = self._device.newLibraryWithSource_options_error_(source, None, None)
        if isinstance(result, tuple):
            library, error = result
        else:
            library, error = result, None
        if library is None:
            raise RuntimeError(f"Metal shader compilation failed: {error}")

        kernel_fn = library.newFunctionWithName_("opticalShellWarp")
        if kernel_fn is None:
            raise RuntimeError("opticalShellWarp function not found in Metal library")

        result = self._device.newComputePipelineStateWithFunction_error_(kernel_fn, None)
        if isinstance(result, tuple):
            pipeline, error = result
        else:
            pipeline, error = result, None
        if pipeline is None:
            raise RuntimeError(f"Metal compute pipeline creation failed: {error}")

        self._pipeline = pipeline
        self._output_texture = None
        self._output_texture_size = None
        self._mip_texture = None
        self._mip_texture_size = None
        self._multipass_textures = [None, None]
        self._multipass_texture_size = None
        self._accum_textures = [None, None]  # ping-pong accumulation buffers
        self._accum_texture_size = None
        self._accum_index = 0
        self._accum_generation = 0  # incremented on resize for atomicity
        self._last_warp_dispatches_by_client = {}
        self._ensure_diagnostics_fields()

        # Cache threadgroup dimensions — these are hardware constants
        self._thread_exec_width = pipeline.threadExecutionWidth()
        self._max_tg_height = pipeline.maxTotalThreadsPerThreadgroup() // self._thread_exec_width

        logger.info("Metal warp pipeline created (threadgroup=%dx%d)",
                     self._thread_exec_width, self._max_tg_height)

    def _ensure_diagnostics_fields(self) -> None:
        defaults = {
            "_drawable_copy_frames": 0,
            "_drawable_copy_pixels": 0,
            "_mip_generation_frames": 0,
            "_mip_generation_source_pixels": 0,
            "_warp_dispatches": 0,
            "_warp_dispatch_pixels": 0,
        }
        if not hasattr(self, "_diagnostics_lock"):
            self._diagnostics_lock = threading.Lock()
        for name, value in defaults.items():
            if not hasattr(self, name):
                setattr(self, name, value)

    def _record_drawable_copy(self, width, height) -> None:
        self._ensure_diagnostics_fields()
        with self._diagnostics_lock:
            self._drawable_copy_frames += 1
            self._drawable_copy_pixels += _diagnostic_pixels(width, height)

    def _record_mip_generation(self, width, height) -> None:
        self._ensure_diagnostics_fields()
        with self._diagnostics_lock:
            self._mip_generation_frames += 1
            self._mip_generation_source_pixels += _diagnostic_pixels(width, height)

    def _record_warp_dispatch(self, width, height) -> None:
        self._ensure_diagnostics_fields()
        with self._diagnostics_lock:
            self._warp_dispatches += 1
            self._warp_dispatch_pixels += _diagnostic_pixels(width, height)

    def _record_client_warp_dispatch(self, config, width, height) -> None:
        self._record_warp_dispatch(width, height)
        client_id = str(config.get("client_id") or "")
        outcome = self._last_warp_dispatches_by_client.setdefault(
            client_id, {"dispatch_count": 0, "skip_reason": "no_dispatch_recorded"}
        )
        outcome["dispatch_count"] += 1
        outcome["skip_reason"] = None

    def warp_dispatches_by_client_snapshot(self) -> dict[str, dict[str, int | str | bool | None]]:
        return {client_id: dict(outcome) for client_id, outcome in self._last_warp_dispatches_by_client.items()}

    def diagnostics_snapshot(self) -> dict[str, int | float]:
        """Return counters for the full-screen copy/mip work feeding the shell."""
        self._ensure_diagnostics_fields()
        with self._diagnostics_lock:
            drawable_copy_frames = int(self._drawable_copy_frames)
            drawable_copy_pixels = int(self._drawable_copy_pixels)
            mip_generation_frames = int(self._mip_generation_frames)
            mip_generation_source_pixels = int(self._mip_generation_source_pixels)
            warp_dispatches = int(self._warp_dispatches)
            warp_dispatch_pixels = int(self._warp_dispatch_pixels)
        return {
            "drawable_copy_frames": drawable_copy_frames,
            "drawable_copy_pixels": drawable_copy_pixels,
            "mip_generation_frames": mip_generation_frames,
            "mip_generation_source_pixels": mip_generation_source_pixels,
            "warp_dispatches": warp_dispatches,
            "warp_dispatch_pixels": warp_dispatch_pixels,
            "avg_drawable_copy_mp": drawable_copy_pixels / max(drawable_copy_frames, 1) / 1_000_000.0,
            "avg_mip_generation_source_mp": mip_generation_source_pixels / max(mip_generation_frames, 1) / 1_000_000.0,
            "avg_warp_dispatch_mp": warp_dispatch_pixels / max(warp_dispatches, 1) / 1_000_000.0,
        }

    def warp_iosurface(self, input_surface, *, width, height, shell_config):
        """Run the warp on an IOSurface and return a new IOSurface with the result."""
        import objc

        # Create input texture from IOSurface
        from Foundation import NSDictionary
        tex_desc = objc.lookUpClass("MTLTextureDescriptor").texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            80,  # MTLPixelFormatBGRA8Unorm
            width, height, False,
        )
        tex_desc.setUsage_(1 | 2)  # read | write

        input_texture = self._device.newTextureWithDescriptor_iosurface_plane_(
            tex_desc, input_surface, 0,
        )
        if input_texture is None:
            return None

        # Create or reuse output texture
        if self._output_texture_size != (width, height):
            self._output_texture = self._device.newTextureWithDescriptor_(tex_desc)
            self._output_texture_size = (width, height)

        # Use separate accum textures with temporal_blend=1.0 (full replace)
        self._ensure_accum_textures(width, height)
        shell_config_copy = dict(shell_config)
        shell_config_copy["temporal_blend"] = 1.0
        params_data = _pack_warp_params(width, height, shell_config_copy)
        params_buffer = _create_metal_buffer(self._device, params_data)

        # Encode and dispatch
        command_buffer = self._command_queue.commandBuffer()
        encoder = command_buffer.computeCommandEncoder()
        encoder.setComputePipelineState_(self._pipeline)
        encoder.setTexture_atIndex_(input_texture, 0)
        encoder.setTexture_atIndex_(self._output_texture, 1)
        encoder.setTexture_atIndex_(self._accum_textures[0], 2)
        encoder.setTexture_atIndex_(self._accum_textures[1], 3)
        encoder.setBuffer_offset_atIndex_(params_buffer, 0, 0)

        threadgroup_size = (self._thread_exec_width, min(self._max_tg_height, height), 1)
        grid_size = (width, height, 1)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
        encoder.endEncoding()

        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        return self._output_texture

    def _ensure_accum_textures(self, width, height):
        """Create or resize ping-pong accumulation textures for temporal AA.

        Uses a generation counter for atomicity — callers snapshot the
        generation before dispatching and check it hasn't changed before
        flipping the index.  This prevents a resize between dispatch and
        flip from corrupting the ping-pong state.
        """
        if self._accum_texture_size == (width, height):
            return
        import objc
        desc = objc.lookUpClass("MTLTextureDescriptor").texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            80, width, height, False,
        )
        desc.setUsage_(1 | 2)  # read | write
        self._accum_textures = [
            self._device.newTextureWithDescriptor_(desc),
            self._device.newTextureWithDescriptor_(desc),
        ]
        self._accum_texture_size = (width, height)
        self._accum_index = 0
        self._accum_generation += 1
        if self._accum_textures[0] is None or self._accum_textures[1] is None:
            logger.warning("Failed to create accumulation textures %dx%d", width, height)
            self._accum_textures = [None, None]

    def _ensure_multipass_textures(self, width, height):
        """Create full-frame ping-pong textures for layered shell composition."""
        if getattr(self, "_multipass_texture_size", None) == (width, height):
            return
        import objc
        desc = objc.lookUpClass("MTLTextureDescriptor").texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            80, width, height, False,
        )
        desc.setUsage_(1 | 2)  # read | write
        self._multipass_textures = [
            self._device.newTextureWithDescriptor_(desc),
            self._device.newTextureWithDescriptor_(desc),
        ]
        self._multipass_texture_size = (width, height)
        if self._multipass_textures[0] is None or self._multipass_textures[1] is None:
            logger.warning("Failed to create multipass textures %dx%d", width, height)
            self._multipass_textures = [None, None]

    def reset_temporal_state(self):
        """Force next frame to fully replace the accumulator.

        Call this when the compositor restarts so the first frame doesn't
        blend with stale content from a previous session.
        """
        self._accum_generation += 1

    def warp_to_drawable(self, input_surface, drawable, *, width, height, shell_config,
                         on_completed=None):
        """Run the warp and blit the result to a CAMetalLayer drawable.

        Returns True if the drawable was presented, False on failure.
        The entire pipeline stays on GPU — no CPU pixel copy.
        """
        import objc

        shell_configs = [dict(shell_config)] if isinstance(shell_config, dict) else [
            dict(config) for config in shell_config if config
        ]
        self._last_warp_dispatches_by_client = {
            str(config.get("client_id") or ""): {
                "dispatch_count": 0,
                "skip_reason": "no_dispatch_recorded",
                "composited_to_drawable_texture": False,
            }
            for config in shell_configs
        }

        # Input texture from IOSurface (single-level, no mipmaps)
        tex_desc = objc.lookUpClass("MTLTextureDescriptor").texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            80,  # MTLPixelFormatBGRA8Unorm
            width, height, False,
        )
        tex_desc.setUsage_(1)  # read

        input_texture = self._device.newTextureWithDescriptor_iosurface_plane_(
            tex_desc, input_surface, 0,
        )
        if input_texture is None:
            for outcome in self._last_warp_dispatches_by_client.values():
                outcome["skip_reason"] = "input_texture_unavailable"
            return False

        # Output is the drawable's texture
        output_texture = drawable.texture()
        if output_texture is None:
            for outcome in self._last_warp_dispatches_by_client.values():
                outcome["skip_reason"] = "output_texture_unavailable"
            return False

        out_w = output_texture.width()
        out_h = output_texture.height()
        in_w = input_texture.width()
        in_h = input_texture.height()

        # Dimension mismatch = skip warp, just present
        if in_w != out_w or in_h != out_h or in_w <= 0 or in_h <= 0:
            for outcome in self._last_warp_dispatches_by_client.values():
                outcome["skip_reason"] = "drawable_input_dimension_mismatch"
            command_buffer = self._command_queue.commandBuffer()
            _present_drawable(command_buffer, drawable, on_completed)
            return True

        needs_mip_texture = any(_shell_needs_mip_texture(config) for config in shell_configs)

        # Create or reuse a mipmapped texture only for material shells that
        # actually want blur LOD sampling. Fill-less pressure scars should
        # sample the original input texture directly.
        if needs_mip_texture and (
            self._mip_texture is None or self._mip_texture_size != (in_w, in_h)
        ):
            mip_desc = objc.lookUpClass("MTLTextureDescriptor").texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
                80, in_w, in_h, True,
            )
            mip_desc.setUsage_(1 | 2)
            self._mip_texture = self._device.newTextureWithDescriptor_(mip_desc)
            self._mip_texture_size = (in_w, in_h)
            if self._mip_texture is None:
                logger.warning("Failed to create mipmapped texture %dx%d", in_w, in_h)

        command_buffer = self._command_queue.commandBuffer()

        # Full-screen blit: input → output.  Guarantees the entire
        # drawable is written before presentation (no tearing on 120Hz).
        blit = command_buffer.blitCommandEncoder()
        blit.copyFromTexture_toTexture_(input_texture, output_texture)
        self._record_drawable_copy(in_w, in_h)
        if len(shell_configs) == 1 and needs_mip_texture and self._mip_texture is not None:
            origin = (0, 0, 0)
            size = (in_w, in_h, 1)
            try:
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_(
                    input_texture, 0, 0, origin, size,
                    self._mip_texture, 0, 0, origin,
                )
            except Exception:
                try:
                    blit.copyFromTexture_toTexture_(input_texture, self._mip_texture)
                except Exception:
                    pass
            blit.generateMipmapsForTexture_(self._mip_texture)
            self._record_mip_generation(in_w, in_h)
        blit.endEncoding()

        if len(shell_configs) > 1:
            # Shared fullscreen hosts can carry multiple overlays on the same
            # screen. Apply each shell against the accumulated previous pass:
            # a later seam/radial client must not paint raw captured pixels
            # over the main shell's center while its own dispatch box says
            # "outside my warp zone". Ping-ponging keeps pass-through pixels
            # equal to the previous shell composition instead of the original
            # screen capture.
            self._ensure_accum_textures(out_w, out_h)
            self._ensure_multipass_textures(out_w, out_h)
            accum_read = self._accum_textures[0]
            accum_write = self._accum_textures[1]
            multipass_a, multipass_b = self._multipass_textures
            if multipass_a is None or multipass_b is None:
                for outcome in self._last_warp_dispatches_by_client.values():
                    outcome["skip_reason"] = "multipass_texture_unavailable"
                _present_drawable(command_buffer, drawable, on_completed)
                return True
            current_source = output_texture
            for index, config in enumerate(shell_configs):
                box_x0, box_y0, box_x1, box_y1 = _warp_dispatch_box(out_w, out_h, config)
                box_w = box_x1 - box_x0
                box_h = box_y1 - box_y0
                if box_w <= 0 or box_h <= 0:
                    self._last_warp_dispatches_by_client[str(config.get("client_id") or "")]["skip_reason"] = "empty_dispatch_box"
                    continue
                pass_dest = (
                    output_texture
                    if index == len(shell_configs) - 1
                    else (multipass_a if index % 2 == 0 else multipass_b)
                )
                prepare_mips = _shell_needs_mip_texture(config) and self._mip_texture is not None
                if current_source is not pass_dest or prepare_mips:
                    blit = command_buffer.blitCommandEncoder()
                    if current_source is not pass_dest:
                        blit.copyFromTexture_toTexture_(current_source, pass_dest)
                    if prepare_mips:
                        origin = (0, 0, 0)
                        size = (out_w, out_h, 1)
                        try:
                            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_(
                                current_source, 0, 0, origin, size,
                                self._mip_texture, 0, 0, origin,
                            )
                        except Exception:
                            try:
                                blit.copyFromTexture_toTexture_(current_source, self._mip_texture)
                            except Exception:
                                pass
                        blit.generateMipmapsForTexture_(self._mip_texture)
                        self._record_mip_generation(out_w, out_h)
                    blit.endEncoding()
                warp_config = dict(config)
                warp_config["temporal_blend"] = 1.0
                warp_config["accum_uses_screen_coords"] = True
                params_data = _pack_warp_params(
                    out_w,
                    out_h,
                    warp_config,
                    grid_offset_x=float(box_x0),
                    grid_offset_y=float(box_y0),
                )
                # Each queued encoder reads params later, when the command
                # buffer executes. Reusing one mutable buffer here makes every
                # shell see whichever config was written last.
                params_buffer = _create_metal_buffer(self._device, params_data)
                if params_buffer is None:
                    self._last_warp_dispatches_by_client[str(config.get("client_id") or "")]["skip_reason"] = "parameter_buffer_unavailable"
                    continue
                encoder = command_buffer.computeCommandEncoder()
                encoder.setComputePipelineState_(self._pipeline)
                warp_input = (
                    self._mip_texture
                    if _shell_needs_mip_texture(config) and self._mip_texture is not None
                    else current_source
                )
                encoder.setTexture_atIndex_(warp_input, 0)
                encoder.setTexture_atIndex_(pass_dest, 1)
                if accum_read is not None and accum_write is not None:
                    encoder.setTexture_atIndex_(accum_read, 2)
                    encoder.setTexture_atIndex_(accum_write, 3)
                encoder.setBuffer_offset_atIndex_(params_buffer, 0, 0)
                threadgroup_size = (self._thread_exec_width, min(self._max_tg_height, box_h), 1)
                grid_size = (box_w, box_h, 1)
                encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
                encoder.endEncoding()
                self._record_client_warp_dispatch(config, box_w, box_h)
                current_source = pass_dest
            if current_source is not output_texture:
                final_blit = command_buffer.blitCommandEncoder()
                final_blit.copyFromTexture_toTexture_(current_source, output_texture)
                final_blit.endEncoding()
        else:
            # Pass 2: compute warp over capsule bounding box only
            active_config = shell_configs[0] if shell_configs else {}
            box_x0, box_y0, box_x1, box_y1 = _warp_dispatch_box(out_w, out_h, active_config)
            box_w = box_x1 - box_x0
            box_h = box_y1 - box_y0

            if box_w > 0 and box_h > 0:
                # Accum textures are bounding-box-sized to minimize VRAM.
                self._ensure_accum_textures(box_w, box_h)
                gen_before = self._accum_generation
                accum_read = self._accum_textures[self._accum_index]
                accum_write = self._accum_textures[1 - self._accum_index]

                # First frame after accum resize: fully replace to avoid
                # blending with uninitialized texture data.
                warp_config = active_config
                if gen_before != getattr(self, "_accum_last_used_gen", -1):
                    warp_config = dict(active_config)
                    warp_config["temporal_blend"] = 1.0

                # The command executes asynchronously; each submission must own
                # its parameters until Metal has finished reading them.
                params_data = _pack_warp_params(
                    out_w, out_h, warp_config,
                    grid_offset_x=float(box_x0),
                    grid_offset_y=float(box_y0),
                )
                params_buffer = _create_metal_buffer(self._device, params_data)

                if params_buffer is None:
                    self._last_warp_dispatches_by_client[str(active_config.get("client_id") or "")]["skip_reason"] = "parameter_buffer_unavailable"
                    _present_drawable(command_buffer, drawable, on_completed)
                    return True  # blit-only frame

                encoder = command_buffer.computeCommandEncoder()
                encoder.setComputePipelineState_(self._pipeline)
                warp_input = (
                    self._mip_texture
                    if _shell_needs_mip_texture(active_config) and self._mip_texture is not None
                    else input_texture
                )
                encoder.setTexture_atIndex_(warp_input, 0)
                encoder.setTexture_atIndex_(output_texture, 1)
                if accum_read is not None and accum_write is not None:
                    encoder.setTexture_atIndex_(accum_read, 2)
                    encoder.setTexture_atIndex_(accum_write, 3)
                encoder.setBuffer_offset_atIndex_(params_buffer, 0, 0)

                threadgroup_size = (self._thread_exec_width, min(self._max_tg_height, box_h), 1)
                grid_size = (box_w, box_h, 1)
                encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, threadgroup_size)
                encoder.endEncoding()
                self._record_client_warp_dispatch(active_config, box_w, box_h)

                # Flip accumulation buffer — only if generation hasn't changed
                # (a resize between dispatch and here would invalidate the flip).
                if self._accum_generation == gen_before:
                    self._accum_index = 1 - self._accum_index
                    self._accum_last_used_gen = gen_before
            else:
                self._last_warp_dispatches_by_client[str(active_config.get("client_id") or "")]["skip_reason"] = "empty_dispatch_box"

        for outcome in self._last_warp_dispatches_by_client.values():
            if outcome["dispatch_count"] > 0:
                outcome["composited_to_drawable_texture"] = True
        _present_drawable(command_buffer, drawable, on_completed)
        return True

    @property
    def device(self):
        return self._device

    def create_metal_layer(self, width, height, scale=2.0):
        """Create a CAMetalLayer configured for warp output."""
        import objc
        objc.loadBundle(
            "QuartzCore", globals(),
            bundle_path="/System/Library/Frameworks/QuartzCore.framework",
        )
        CAMetalLayer = objc.lookUpClass("CAMetalLayer")
        layer = CAMetalLayer.alloc().init()
        layer.setDevice_(self._device)
        layer.setPixelFormat_(80)  # MTLPixelFormatBGRA8Unorm
        layer.setFramebufferOnly_(False)
        layer.setDrawableSize_((width * scale, height * scale))
        layer.setContentsScale_(scale)
        layer.setOpaque_(False)
        return layer


class MetalDisplayLinkRenderer:
    """Display-link-driven Metal render loop for optical shell warp.

    Decouples SCK frame ingestion from drawable presentation:
    - SCK callback calls ``submit_iosurface()`` — atomic swap, never blocks.
    - CVDisplayLink fires at display refresh rate, acquires ``nextDrawable()``,
      dispatches the compute shader, presents.

    This eliminates buffer pool starvation: ``nextDrawable()`` is never called
    from the SCK handler queue.
    """

    def __init__(self, pipeline: MetalWarpPipeline, metal_layer):
        self._pipeline = pipeline
        self._metal_layer = metal_layer
        self._lock = threading.Lock()
        self._latest_iosurface = None
        self._latest_width = 0
        self._latest_height = 0
        self._shell_config = None
        self._running = False
        self._display_link = None
        self._frame_count = 0
        self._last_report_time = 0.0
        self._interval_frame_count = 0
        self._presented_count = 0
        self._last_drawable_size = (0, 0)

        # Configure layer for non-blocking presentation
        if hasattr(metal_layer, "setPresentsWithTransaction_"):
            metal_layer.setPresentsWithTransaction_(False)
        # Explicitly request triple buffering (default, but be explicit)
        if hasattr(metal_layer, "setMaximumDrawableCount_"):
            metal_layer.setMaximumDrawableCount_(3)

    def submit_iosurface(self, iosurface, *, width: int, height: int) -> None:
        """Called from SCK handler queue — must never block."""
        with self._lock:
            self._latest_iosurface = iosurface
            self._latest_width = width
            self._latest_height = height

    def set_shell_config(self, config: dict | None) -> None:
        with self._lock:
            self._shell_config = dict(config) if config else None

    def start(self) -> bool:
        """Start the CVDisplayLink render loop."""
        if self._running:
            return True
        try:
            self._display_link = _create_display_link(self._on_display_link)
            if self._display_link is None:
                return False
            _start_display_link(self._display_link)
            self._running = True
            self._last_report_time = time.monotonic()
            logger.info("MetalDisplayLinkRenderer: started")
            return True
        except Exception:
            logger.info("MetalDisplayLinkRenderer: failed to start", exc_info=True)
            return False

    def stop(self) -> None:
        """Stop the CVDisplayLink render loop."""
        if not self._running:
            return
        self._running = False
        dl = self._display_link
        self._display_link = None
        if dl is not None:
            try:
                _stop_display_link(dl)
            except Exception:
                logger.debug("MetalDisplayLinkRenderer: failed to stop display link", exc_info=True)
        with self._lock:
            self._latest_iosurface = None
        logger.info("MetalDisplayLinkRenderer: stopped (%d presented)", self._presented_count)

    @property
    def is_running(self) -> bool:
        return self._running

    def _on_display_link(self) -> None:
        """Called from the CVDisplayLink thread at display refresh rate."""
        if not self._running:
            return

        # Grab latest frame — non-blocking
        with self._lock:
            iosurface = self._latest_iosurface
            w = self._latest_width
            h = self._latest_height
            config = self._shell_config

        if iosurface is None or w <= 0 or h <= 0 or config is None:
            return

        self._frame_count += 1
        self._interval_frame_count += 1

        # Log FPS every 5 seconds
        now = time.monotonic()
        elapsed = now - self._last_report_time
        if elapsed >= 5.0:
            fps = self._interval_frame_count / elapsed if elapsed > 0 else 0
            logger.info(
                "Metal render: %d ticks in %.1fs (%.1f fps), %d presented",
                self._interval_frame_count, elapsed, fps, self._presented_count,
            )
            self._last_report_time = now
            self._interval_frame_count = 0

        try:
            # Update drawable size only when dimensions change
            if self._last_drawable_size != (w, h):
                self._metal_layer.setDrawableSize_((w, h))
                self._last_drawable_size = (w, h)

            # Non-blocking drawable acquisition — if all drawables are busy,
            # skip this frame.  The next vsync will try again.
            drawable = self._metal_layer.nextDrawable()
            if drawable is None:
                if self._frame_count <= 5:
                    logger.info(
                        "Metal render tick[%d]: nextDrawable returned None "
                        "(drawableSize=%s, bounds=%s, frame=%s)",
                        self._frame_count,
                        self._metal_layer.drawableSize() if hasattr(self._metal_layer, "drawableSize") else "?",
                        self._metal_layer.bounds() if hasattr(self._metal_layer, "bounds") else "?",
                        self._metal_layer.frame() if hasattr(self._metal_layer, "frame") else "?",
                    )
                return

            if self._frame_count <= 3:
                logger.info("Metal render tick[%d]: drawable acquired, dispatching warp %dx%d", self._frame_count, w, h)

            if self._pipeline.warp_to_drawable(
                iosurface, drawable, width=w, height=h, shell_config=config,
            ):
                self._presented_count += 1
            elif self._frame_count <= 5:
                logger.info("Metal render tick[%d]: warp_to_drawable returned False", self._frame_count)
        except Exception:
            if self._frame_count <= 10:
                logger.info("Metal render tick[%d] failed", self._frame_count, exc_info=True)


# ---------------------------------------------------------------------------
# CVDisplayLink helpers — ctypes wrappers around CoreVideo C API
# ---------------------------------------------------------------------------

_cv_lib = None


def _get_cv_lib():
    global _cv_lib
    if _cv_lib is not None:
        return _cv_lib
    _cv_lib = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/CoreVideo.framework/CoreVideo"
    )
    return _cv_lib


# CVDisplayLink callback signature:
#   CVReturn (*)(CVDisplayLinkRef, const CVTimeStamp*, const CVTimeStamp*,
#                CVOptionFlags, CVOptionFlags*, void*)
_CVDisplayLinkOutputCallback = ctypes.CFUNCTYPE(
    ctypes.c_int32,       # CVReturn
    ctypes.c_void_p,      # CVDisplayLinkRef
    ctypes.c_void_p,      # inNow
    ctypes.c_void_p,      # inOutputTime
    ctypes.c_uint64,      # flagsIn
    ctypes.POINTER(ctypes.c_uint64),  # flagsOut
    ctypes.c_void_p,      # displayLinkContext
)

# Must prevent GC of callback closures while display link is active
_active_callbacks: dict[int, tuple] = {}


def _create_display_link(python_callback) -> ctypes.c_void_p | None:
    """Create a CVDisplayLink that calls ``python_callback()`` each vsync."""
    cv = _get_cv_lib()

    dl_ref = ctypes.c_void_p()
    err = cv.CVDisplayLinkCreateWithActiveCGDisplays(ctypes.byref(dl_ref))
    if err != 0:
        logger.warning("CVDisplayLinkCreateWithActiveCGDisplays failed: %d", err)
        return None

    def _c_callback(_dl, _now, _out_time, _flags_in, _flags_out, _ctx):
        try:
            python_callback()
        except Exception:
            logger.debug("CVDisplayLink callback exception", exc_info=True)
        return 0  # kCVReturnSuccess

    c_func = _CVDisplayLinkOutputCallback(_c_callback)

    cv.CVDisplayLinkSetOutputCallback.argtypes = [
        ctypes.c_void_p, _CVDisplayLinkOutputCallback, ctypes.c_void_p,
    ]
    cv.CVDisplayLinkSetOutputCallback.restype = ctypes.c_int32
    err = cv.CVDisplayLinkSetOutputCallback(dl_ref, c_func, None)
    if err != 0:
        logger.warning("CVDisplayLinkSetOutputCallback failed: %d", err)
        return None

    # Pin the callback and closure to prevent GC
    _active_callbacks[dl_ref.value] = (c_func, _c_callback)

    return dl_ref


def _start_display_link(dl_ref: ctypes.c_void_p) -> None:
    cv = _get_cv_lib()
    cv.CVDisplayLinkStart.argtypes = [ctypes.c_void_p]
    cv.CVDisplayLinkStart.restype = ctypes.c_int32
    err = cv.CVDisplayLinkStart(dl_ref)
    if err != 0:
        raise RuntimeError(f"CVDisplayLinkStart failed: {err}")


def _pause_display_link(dl_ref: ctypes.c_void_p) -> None:
    cv = _get_cv_lib()
    cv.CVDisplayLinkStop.argtypes = [ctypes.c_void_p]
    cv.CVDisplayLinkStop.restype = ctypes.c_int32
    cv.CVDisplayLinkStop(dl_ref)


def _stop_display_link(dl_ref: ctypes.c_void_p) -> None:
    _pause_display_link(dl_ref)
    # Release callback reference
    _active_callbacks.pop(dl_ref.value, None)


_metal_warp_pipeline = None


def get_metal_warp_pipeline():
    global _metal_warp_pipeline
    if _metal_warp_pipeline is not None:
        return _metal_warp_pipeline or None
    try:
        _metal_warp_pipeline = MetalWarpPipeline()
    except Exception:
        logger.info("Metal warp pipeline unavailable", exc_info=True)
        _metal_warp_pipeline = False
    return _metal_warp_pipeline or None
