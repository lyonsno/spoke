import ctypes
import sys
import types

import pytest

from spoke import metal_warp


def test_metal_warp_dispatch_receipts_are_attributed_by_client():
    pipeline = metal_warp.MetalWarpPipeline.__new__(metal_warp.MetalWarpPipeline)
    pipeline._last_warp_dispatches_by_client = {
        "spoke.teleporter": {"dispatch_count": 0, "skip_reason": "no_dispatch_recorded"}
    }

    pipeline._record_client_warp_dispatch(
        {"client_id": "spoke.teleporter"}, width=24, height=12
    )

    assert pipeline.warp_dispatches_by_client_snapshot() == {
        "spoke.teleporter": {"dispatch_count": 1, "skip_reason": None}
    }


def test_metal_warp_owns_visual_tuning_constants_while_backdrop_is_fallback():
    from spoke import backdrop_stream

    expected_metal_tuning = {
        "_WARP_CENTER_FLOOR": 0.94,
        "_WARP_FIELD_EXPONENT": 0.25,
        "_WARP_EXTERIOR_MAG_STRENGTH": 0.3,
    }

    for name, expected in expected_metal_tuning.items():
        assert getattr(metal_warp, name) == pytest.approx(expected)
        assert getattr(metal_warp, name) != getattr(backdrop_stream, name)


def test_warp_alias_mip_bias_stays_zero_for_near_identity_warp():
    assert metal_warp._warp_alias_mip_bias(1.0, 1.0) == 0.0
    assert metal_warp._warp_alias_mip_bias(1.08, 0.96) == 0.0


def test_warp_alias_mip_bias_rises_for_violent_warp():
    assert metal_warp._warp_alias_mip_bias(2.6, 1.7) > 0.0
    assert metal_warp._warp_alias_mip_bias(0.38, 0.52) > 0.0


def test_pack_warp_params_uses_shell_specific_bleed_zone_frac():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "bleed_zone_frac": 0.8,
            "exterior_mix_width_points": 20.0,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)
    assert values[16] == pytest.approx(0.8)
    assert values[17] == pytest.approx(20.0)


def test_pack_warp_params_uses_shell_specific_axis_squeeze():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "x_squeeze": 3.25,
            "y_squeeze": 1.2,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)
    assert values[18] == pytest.approx(3.25)
    assert values[19] == pytest.approx(1.2)


def test_pack_warp_params_uses_shell_specific_mip_blur_strength():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "mip_blur_strength": 0.0,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)
    assert values[20] == pytest.approx(0.0)


def test_pack_warp_params_uses_shell_specific_scar_mode_controls():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "warp_mode": 1.0,
            "scar_amount": -0.25,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)
    assert values[21] == pytest.approx(1.0)
    assert values[22] == pytest.approx(-0.25)


def test_pack_warp_params_uses_shell_specific_seam_pucker_controls():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "warp_mode": 1.0,
            "scar_amount": 0.75,
            "scar_seam_length_frac": 0.62,
            "scar_seam_thickness_frac": 0.44,
            "scar_seam_focus_frac": 0.27,
            "scar_vertical_grip": 0.51,
            "scar_horizontal_grip": 0.19,
            "scar_axis_rotation": 1.0,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)

    assert values[23] == pytest.approx(0.62)
    assert values[24] == pytest.approx(0.44)
    assert values[25] == pytest.approx(0.27)
    assert values[26] == pytest.approx(0.51)
    assert values[27] == pytest.approx(0.19)
    assert values[28] == pytest.approx(1.0)


def test_pack_warp_params_uses_shell_specific_gpu_material_controls():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "gpu_material_enabled": 1.0,
            "gpu_material_brightness": 0.82,
            "gpu_material_opacity": 0.74,
            "gpu_material_feather_points": 140.0,
            "gpu_material_fill_overscan_points": 5.2,
            "gpu_material_base_width_points": 640.0,
            "gpu_material_base_height_points": 120.0,
            "gpu_material_base_corner_radius_points": 20.0,
            "gpu_material_height_frac": 0.45,
            "gpu_material_text_contrast_bias": 0.64,
            "gpu_material_ridge_emphasis": 0.35,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)

    assert values[29] == pytest.approx(1.0)
    assert values[30] == pytest.approx(0.82)
    assert values[31] == pytest.approx(0.74)
    assert values[32] == pytest.approx(140.0)
    assert values[33] == pytest.approx(5.2)
    assert values[34] == pytest.approx(640.0)
    assert values[35] == pytest.approx(120.0)
    assert values[36] == pytest.approx(20.0)
    assert values[37] == pytest.approx(0.45)
    assert values[38] == pytest.approx(0.64)
    assert values[39] == pytest.approx(0.35)


def test_pack_warp_params_uses_captured_carrier_clip_flag():
    payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "include_carrier_window_in_capture": True,
            "clip_captured_carrier_to_shell": True,
        },
    )
    values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, payload)

    assert values[40] == pytest.approx(1.0)


def test_pack_warp_params_marks_fullscreen_accumulator_coordinate_mode():
    local_payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 640.0,
            "content_height_points": 120.0,
        },
    )
    fullscreen_payload = metal_warp._pack_warp_params(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "accum_uses_screen_coords": True,
        },
    )

    local_values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, local_payload)
    fullscreen_values = metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, fullscreen_payload)

    assert local_values[41] == pytest.approx(0.0)
    assert fullscreen_values[41] == pytest.approx(1.0)


def test_metal_shader_suppresses_captured_carrier_source_plate_outside_shell():
    source = metal_warp._metal_shader_source()

    assert "clipCapturedCarrierToShell" in source
    assert "carrierPlateEscapeSample" in source
    assert "clipCapturedCarrier && insideCarrierRect" in source
    assert "passthroughSample = carrierPlateEscapeSample" in source


def test_metal_shader_preserves_captured_carrier_deep_interior_unwarped():
    source = metal_warp._metal_shader_source()

    assert "capturedCarrierPayloadPassthrough" in source
    assert "float carrierInteriorInset" in source
    assert "capsuleSdf < -carrierInteriorInset" in source
    assert "float4 carrierPayloadColor = inTexture.sample(bilinearSampler, d)" in source
    payload_block = source.split("bool capturedCarrierPayloadPassthrough", 1)[1].split(
        "float scaleX =",
        1,
    )[0]
    assert "capsuleSdf < 0.0f" not in payload_block


def test_metal_shader_keeps_captured_carrier_exterior_warp_before_source_escape():
    source = metal_warp._metal_shader_source()

    assert "float2 sourceP = result - c;" in source
    assert "float sourceCarrierPlateSdf = sdStadium" in source
    assert "carrierPlateSpineHalfX" in source
    assert "carrierPlateHalfRect" in source
    assert "result = carrierPlateEscapeSample(result, c, sourceP, carrierPlateHalfRect, params);" in source
    assert "result = carrierPlateEscapeSample(d, c, p, halfRect, params);" not in source
    assert "scaleX = 1.0f;" not in source.split("float2 sourceP = result - c;", 1)[1].split(
        "// Depth-dependent blur via mipmap LOD.",
        1,
    )[0]


def test_metal_shader_composes_gpu_shell_material_after_warp_sampling():
    source = metal_warp._metal_shader_source()

    assert "gpuMaterialEnabled" in source
    assert "gpuMaterialBaseWidth" in source
    assert "gpuMaterialHeightFrac" in source
    assert "gpuMaterialTextContrastBias" in source
    assert "gpuMaterialRidgeEmphasis" in source
    assert "shellMaterialColorForBrightness" in source
    assert "shellMaterialAlphaForSdf" in source
    assert "composeShellMaterial" in source
    assert "warpedColor = composeShellMaterial" in source


def test_metal_material_alpha_is_not_locally_brightness_dependent():
    source = metal_warp._metal_shader_source()
    alpha_fn = source.split("float shellMaterialAlphaForSdf", 1)[1].split(
        "float4 composeShellMaterial",
        1,
    )[0]

    assert "gpuMaterialBrightness" not in alpha_fn
    assert "shellMaterialAlphaMultiplierForBrightness" not in alpha_fn
    assert "mix(0.60f, 0.85f" not in alpha_fn


def test_metal_shader_can_rotate_seam_scar_axis_for_pucker_tuning():
    source = metal_warp._metal_shader_source()
    seam_branch = source.split("Seam-tension scar:", 1)[1].split(
        "float curveBoost",
        1,
    )[0]

    assert "scarAxisRotation" in seam_branch
    assert "float2 rotatedP = float2(p.y, p.x)" in seam_branch
    assert "mix(normalDisplacement, rotatedDisplacement" in seam_branch


def test_metal_shader_has_mirrored_seam_lip_mode():
    source = metal_warp._metal_shader_source()
    assert "Mirrored seam lip:" in source
    mirrored_branch = source.split("Mirrored seam lip:", 1)[1].split(
        "Radial scar:",
        1,
    )[0]

    assert "float foldedY = abs(p.y)" in mirrored_branch
    assert "float side = p.y < 0.0f ? -1.0f : 1.0f" in mirrored_branch
    assert "float2 rotatedFoldedP = float2(foldedY, p.x)" in mirrored_branch
    assert "float2 foldedDisplacement = float2(rotatedDisplacement.y, rotatedDisplacement.x)" in mirrored_branch
    assert "float2 displacement = float2(foldedDisplacement.x, side * foldedDisplacement.y)" in mirrored_branch


def test_metal_shader_has_separate_radial_scar_mode():
    source = metal_warp._metal_shader_source()
    assert "params.warpMode > 1.5f" in source
    assert "Radial scar" in source


def test_radial_scar_uses_asymptotic_exponential_falloff():
    source = metal_warp._metal_shader_source()
    radial_branch = source.split("Radial scar:", 1)[1].split(
        "Seam-tension scar:",
        1,
    )[0]

    assert "exp(-" in radial_branch
    assert "smoothstep" not in radial_branch


def test_warp_dispatch_box_respects_shell_specific_bleed_zone_frac():
    wide = metal_warp._warp_dispatch_box(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "bleed_zone_frac": 0.8,
        },
    )
    tight = metal_warp._warp_dispatch_box(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "bleed_zone_frac": 0.4,
        },
    )
    assert tight[0] > wide[0]
    assert tight[1] > wide[1]
    assert tight[2] < wide[2]
    assert tight[3] < wide[3]


def test_warp_dispatch_box_respects_shell_specific_corner_radius():
    rounder = metal_warp._warp_dispatch_box(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 60.0,
            "bleed_zone_frac": 0.8,
        },
    )
    squarer = metal_warp._warp_dispatch_box(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 640.0,
            "content_height_points": 120.0,
            "corner_radius_points": 20.0,
            "bleed_zone_frac": 0.8,
        },
    )
    assert squarer[0] > rounder[0]
    assert squarer[1] > rounder[1]
    assert squarer[2] < rounder[2]
    assert squarer[3] < rounder[3]


def test_warp_dispatch_box_covers_stable_gpu_material_basis():
    box = metal_warp._warp_dispatch_box(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 72.0,
            "content_height_points": 8.0,
            "corner_radius_points": 4.0,
            "bleed_zone_frac": 0.0,
            "gpu_material_enabled": 1.0,
            "gpu_material_base_width_points": 640.0,
            "gpu_material_base_height_points": 120.0,
            "gpu_material_height_frac": 0.25,
        },
    )

    assert box[0] <= 400
    assert box[2] >= 1040
    assert box[1] <= 435
    assert box[3] >= 465


def test_clipped_captured_carrier_dispatch_covers_stable_source_plate_during_reveal():
    box = metal_warp._warp_dispatch_box(
        1440.0,
        900.0,
        {
            "center_x": 720.0,
            "center_y": 450.0,
            "content_width_points": 72.0,
            "content_height_points": 8.0,
            "corner_radius_points": 4.0,
            "bleed_zone_frac": 0.0,
            "gpu_material_enabled": 1.0,
            "gpu_material_base_width_points": 640.0,
            "gpu_material_base_height_points": 120.0,
            "gpu_material_base_corner_radius_points": 28.0,
            "gpu_material_height_frac": 0.04,
            "clip_captured_carrier_to_shell": True,
        },
    )

    assert box[0] <= 400
    assert box[2] >= 1040
    assert box[1] <= 390
    assert box[3] >= 510


def test_warp_exterior_mix_weight_keeps_boundary_strength_but_starts_later_with_tighter_width():
    assert metal_warp._warp_exterior_mix_weight(0.0, 40.0) == pytest.approx(1.0)
    assert metal_warp._warp_exterior_mix_weight(0.0, 20.0) == pytest.approx(1.0)
    assert metal_warp._warp_exterior_mix_weight(10.0, 20.0) < metal_warp._warp_exterior_mix_weight(10.0, 40.0)
    assert metal_warp._warp_exterior_mix_weight(30.0, 20.0) == pytest.approx(0.0)


@pytest.fixture
def queued_warp_pipeline(monkeypatch):
    """Retain queued resources without simulating GPU completion."""

    class FakeBuffer:
        def __init__(self, data_or_length):
            if isinstance(data_or_length, bytes):
                self._raw = ctypes.create_string_buffer(data_or_length)
            else:
                self._raw = ctypes.create_string_buffer(int(data_or_length))

        def contents(self):
            return ctypes.addressof(self._raw)

        def payload(self):
            return bytes(self._raw.raw[: metal_warp._WARP_PARAMS_SIZE])

    class FakeTexture:
        def __init__(self, width, height, label):
            self._width = width
            self._height = height
            self.label = label

        def width(self):
            return self._width

        def height(self):
            return self._height

    class FakeTextureDescriptor:
        def __init__(self, width=0, height=0):
            self.width = width
            self.height = height

        @classmethod
        def texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            cls, _fmt, width, height, _mipmapped
        ):
            return cls(width, height)

        def setUsage_(self, _usage):
            return None

    fake_objc = types.ModuleType("objc")
    fake_objc.lookUpClass = lambda name: FakeTextureDescriptor
    monkeypatch.setitem(sys.modules, "objc", fake_objc)

    class FakeDevice:
        def __init__(self):
            self.created_textures = 0

        def newTextureWithDescriptor_iosurface_plane_(self, desc, _surface, _plane):
            return FakeTexture(desc.width, desc.height, "input")

        def newTextureWithDescriptor_(self, desc):
            self.created_textures += 1
            return FakeTexture(desc.width, desc.height, f"scratch-{self.created_textures}")

        def newBufferWithLength_options_(self, length, _options):
            return FakeBuffer(length)

        def newBufferWithBytes_length_options_(self, data, _length, _options):
            return FakeBuffer(data)

    class FakeBlitEncoder:
        def __init__(self):
            self.copies = []

        def copyFromTexture_toTexture_(self, src, dst):
            self.copies.append((src.label, dst.label))
            return None

        def copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_(
            self, src, _src_slice, _src_level, _origin, _size, dst, _dst_slice, _dst_level, _dst_origin
        ):
            self.copies.append((src.label, dst.label))
            return None

        def generateMipmapsForTexture_(self, _texture):
            return None

        def endEncoding(self):
            return None

    class FakeComputeEncoder:
        def __init__(self):
            self.params_buffer = None
            self.source_texture = None
            self.dest_texture = None

        def setComputePipelineState_(self, _pipeline):
            return None

        def setTexture_atIndex_(self, texture, index):
            if index == 0:
                self.source_texture = texture
            elif index == 1:
                self.dest_texture = texture
            return None

        def setBuffer_offset_atIndex_(self, buffer, _offset, index):
            if index == 0:
                self.params_buffer = buffer

        def dispatchThreads_threadsPerThreadgroup_(self, _grid, _threadgroup):
            return None

        def endEncoding(self):
            return None

    class FakeCommandBuffer:
        def __init__(self):
            self.encoders = []
            self.blit_encoders = []

        def blitCommandEncoder(self):
            encoder = FakeBlitEncoder()
            self.blit_encoders.append(encoder)
            return encoder

        def computeCommandEncoder(self):
            encoder = FakeComputeEncoder()
            self.encoders.append(encoder)
            return encoder

        def presentDrawable_(self, _drawable):
            return None

        def commit(self):
            return None

    class FakeCommandQueue:
        def __init__(self):
            self.command_buffers = []

        def commandBuffer(self):
            command_buffer = FakeCommandBuffer()
            self.command_buffers.append(command_buffer)
            return command_buffer

    class FakeDrawable:
        def texture(self):
            return FakeTexture(100, 50, "drawable")

    monkeypatch.setattr(
        metal_warp,
        "_create_metal_buffer",
        lambda _device, data: FakeBuffer(data),
    )

    pipeline = metal_warp.MetalWarpPipeline.__new__(metal_warp.MetalWarpPipeline)
    pipeline._device = FakeDevice()
    pipeline._command_queue = FakeCommandQueue()
    pipeline._pipeline = object()
    pipeline._mip_texture = None
    pipeline._mip_texture_size = None
    pipeline._accum_textures = [None, None]
    pipeline._accum_texture_size = None
    pipeline._accum_index = 0
    pipeline._accum_generation = 0
    pipeline._thread_exec_width = 8
    pipeline._max_tg_height = 8
    pipeline._params_buffer = FakeBuffer(metal_warp._WARP_PARAMS_SIZE)

    return pipeline, FakeDrawable


def test_single_shell_queued_parameters_survive_next_submission(queued_warp_pipeline):
    pipeline, drawable = queued_warp_pipeline
    config = {"center_x": 25.0, "center_y": 20.0,
              "content_width_points": 20.0, "content_height_points": 10.0,
              "mip_blur_strength": 0.0}
    assert pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
                                     shell_config=config)
    first = pipeline._command_queue.command_buffers[-1].encoders[0].params_buffer
    payload = first.payload()
    assert pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
                                     shell_config={**config, "center_x": 75.0})
    second = pipeline._command_queue.command_buffers[-1].encoders[0].params_buffer
    assert first.payload() == payload
    assert metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, second.payload())[10] == 75.0


def test_drawable_completion_is_async_and_reports_gpu_failure(queued_warp_pipeline):
    from types import SimpleNamespace
    pipeline, drawable = queued_warp_pipeline
    queue = pipeline._command_queue
    original = queue.commandBuffer
    handlers = []
    def command_buffer():
        value = original()
        value.addCompletedHandler_ = handlers.append
        return value
    queue.commandBuffer = command_buffer
    finished = []
    config = {"center_x": 25.0, "center_y": 20.0,
              "content_width_points": 20.0, "content_height_points": 10.0}
    assert pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
                                     shell_config=config, on_completed=finished.append)
    assert finished == []
    handlers.pop()(SimpleNamespace(status=lambda: 4))
    assert finished == [True]
    assert pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
                                     shell_config=config, on_completed=finished.append)
    handlers.pop()(SimpleNamespace(status=lambda: 5))
    assert finished == [True, False]


@pytest.mark.parametrize("width,height", [(101, 50), (100, 51)])
def test_mismatched_drawable_cannot_acknowledge_fresh_content(queued_warp_pipeline, width, height):
    pipeline, drawable = queued_warp_pipeline
    queue = pipeline._command_queue
    original = queue.commandBuffer
    handlers = []
    def command_buffer():
        value = original()
        value.addCompletedHandler_ = handlers.append
        return value
    queue.commandBuffer = command_buffer
    finished = []
    assert not pipeline.warp_to_drawable(object(), drawable(), width=width, height=height,
        shell_config={"center_x": 25.0, "center_y": 20.0,
                      "content_width_points": 20.0, "content_height_points": 10.0},
        on_completed=finished.append)
    assert queue.command_buffers == []
    assert handlers == [] and finished == []


def test_multipass_prepares_blur_only_from_each_consumed_source(queued_warp_pipeline):
    pipeline, drawable = queued_warp_pipeline
    config = {"center_x": 25.0, "center_y": 20.0,
              "content_width_points": 20.0, "content_height_points": 10.0,
              "mip_blur_strength": 1.0}
    assert pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
                                     shell_config=[config, {**config, "center_x": 75.0}])
    command = pipeline._command_queue.command_buffers[-1]
    copies = [pair for encoder in command.blit_encoders for pair in encoder.copies]
    assert not any(src == "input" and dst.startswith("scratch-") for src, dst in copies)
    assert len(copies) == 5
    assert pipeline.diagnostics_snapshot()["mip_generation_frames"] == 2


def test_multi_shell_draw_uses_distinct_params_buffers(queued_warp_pipeline):
    """Each shell pass needs immutable params for the queued Metal command."""
    pipeline, FakeDrawable = queued_warp_pipeline

    assert pipeline.warp_to_drawable(
        object(),
        FakeDrawable(),
        width=100,
        height=50,
        shell_config=[
            {
                "center_x": 25.0,
                "center_y": 20.0,
                "content_width_points": 20.0,
                "content_height_points": 10.0,
                "mip_blur_strength": 1.0,
                "client_id": "client-a",
            },
            {
                "center_x": 75.0,
                "center_y": 20.0,
                "content_width_points": 20.0,
                "content_height_points": 10.0,
                "mip_blur_strength": 0.0,
                "client_id": "client-b",
            },
            {
                "center_x": 500.0,
                "center_y": 20.0,
                "content_width_points": 20.0,
                "content_height_points": 10.0,
                "mip_blur_strength": 0.0,
                "client_id": "client-c",
            },
        ],
    )

    encoders = pipeline._command_queue.command_buffers[-1].encoders
    params_buffers = [encoder.params_buffer for encoder in encoders]

    assert len(params_buffers) == 2
    assert len({id(buffer) for buffer in params_buffers}) == 2
    assert encoders[1].source_texture is encoders[0].dest_texture
    assert encoders[1].source_texture.label != "input"
    assert encoders[-1].dest_texture.label.startswith("scratch-")
    blit_copies = [
        pair
        for encoder in pipeline._command_queue.command_buffers[-1].blit_encoders
        for pair in encoder.copies
    ]
    assert blit_copies[-1] == (encoders[-1].dest_texture.label, "drawable")
    outcomes = pipeline.warp_dispatches_by_client_snapshot()
    assert outcomes["client-a"]["composited_to_drawable_texture"] is True
    assert outcomes["client-b"]["composited_to_drawable_texture"] is True
    assert outcomes["client-c"]["skip_reason"] == "empty_dispatch_box"
    assert [
        metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, buffer.payload())[10]
        for buffer in params_buffers
    ] == [pytest.approx(25.0), pytest.approx(75.0)]
    assert [
        metal_warp.struct.unpack(metal_warp._WARP_PARAMS_FORMAT, buffer.payload())[41]
        for buffer in params_buffers
    ] == [pytest.approx(1.0), pytest.approx(1.0)]


@pytest.mark.parametrize("used_mip", [False, True])
def test_skipped_prefix_still_prepares_visible_final_blur(queued_warp_pipeline, used_mip):
    pipeline, drawable = queued_warp_pipeline
    config = {"center_x": 25.0, "center_y": 20.0,
              "content_width_points": 20.0, "content_height_points": 10.0,
              "mip_blur_strength": 1.0}
    if used_mip:
        pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
                                  shell_config=config)
    before = pipeline.diagnostics_snapshot()["mip_generation_frames"]
    pipeline.warp_to_drawable(object(), drawable(), width=100, height=50,
        shell_config=[{**config, "center_x": -1000.0}, config])
    command = pipeline._command_queue.command_buffers[-1]
    assert len(command.encoders) == 1
    assert pipeline.diagnostics_snapshot()["mip_generation_frames"] - before == 1
    copies = [pair for encoder in command.blit_encoders for pair in encoder.copies]
    assert ("drawable", command.encoders[0].source_texture.label) in copies


def test_warp_diagnostics_record_fullscreen_mip_cost_against_bounded_shell(monkeypatch):
    """Current blur source work is full-frame even when the shell dispatch is bounded."""

    class FakeBuffer:
        def __init__(self, data_or_length):
            if isinstance(data_or_length, bytes):
                self._raw = ctypes.create_string_buffer(data_or_length)
            else:
                self._raw = ctypes.create_string_buffer(int(data_or_length))

        def contents(self):
            return ctypes.addressof(self._raw)

    class FakeTexture:
        def __init__(self, width, height):
            self._width = width
            self._height = height

        def width(self):
            return self._width

        def height(self):
            return self._height

    class FakeTextureDescriptor:
        def __init__(self, width=0, height=0):
            self.width = width
            self.height = height

        @classmethod
        def texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            cls, _fmt, width, height, _mipmapped
        ):
            return cls(width, height)

        def setUsage_(self, _usage):
            return None

    fake_objc = types.ModuleType("objc")
    fake_objc.lookUpClass = lambda name: FakeTextureDescriptor
    monkeypatch.setitem(sys.modules, "objc", fake_objc)

    class FakeDevice:
        def newTextureWithDescriptor_iosurface_plane_(self, desc, _surface, _plane):
            return FakeTexture(desc.width, desc.height)

        def newTextureWithDescriptor_(self, desc):
            return FakeTexture(desc.width, desc.height)

        def newBufferWithLength_options_(self, length, _options):
            return FakeBuffer(length)

        def newBufferWithBytes_length_options_(self, data, _length, _options):
            return FakeBuffer(data)

    class FakeBlitEncoder:
        def copyFromTexture_toTexture_(self, *_args):
            return None

        def copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_(
            self, *_args
        ):
            return None

        def generateMipmapsForTexture_(self, _texture):
            return None

        def endEncoding(self):
            return None

    class FakeComputeEncoder:
        def setComputePipelineState_(self, _pipeline):
            return None

        def setTexture_atIndex_(self, _texture, _index):
            return None

        def setBuffer_offset_atIndex_(self, _buffer, _offset, _index):
            return None

        def dispatchThreads_threadsPerThreadgroup_(self, _grid, _threadgroup):
            return None

        def endEncoding(self):
            return None

    class FakeCommandBuffer:
        def blitCommandEncoder(self):
            return FakeBlitEncoder()

        def computeCommandEncoder(self):
            return FakeComputeEncoder()

        def presentDrawable_(self, _drawable):
            return None

        def commit(self):
            return None

    class FakeCommandQueue:
        def commandBuffer(self):
            return FakeCommandBuffer()

    class FakeDrawable:
        def texture(self):
            return FakeTexture(100, 50)

    pipeline = metal_warp.MetalWarpPipeline.__new__(metal_warp.MetalWarpPipeline)
    pipeline._device = FakeDevice()
    pipeline._command_queue = FakeCommandQueue()
    pipeline._pipeline = object()
    pipeline._mip_texture = None
    pipeline._mip_texture_size = None
    pipeline._accum_textures = [None, None]
    pipeline._accum_texture_size = None
    pipeline._accum_index = 0
    pipeline._accum_generation = 0
    pipeline._thread_exec_width = 8
    pipeline._max_tg_height = 8
    pipeline._params_buffer = FakeBuffer(metal_warp._WARP_PARAMS_SIZE)

    shell_config = {
        "center_x": 50.0,
        "center_y": 25.0,
        "content_width_points": 20.0,
        "content_height_points": 10.0,
        "bleed_zone_frac": 0.0,
    }
    expected_box = metal_warp._warp_dispatch_box(100, 50, shell_config)
    expected_dispatch_pixels = (expected_box[2] - expected_box[0]) * (expected_box[3] - expected_box[1])

    assert pipeline.warp_to_drawable(
        object(),
        FakeDrawable(),
        width=100,
        height=50,
        shell_config=shell_config,
    )

    diagnostics = pipeline.diagnostics_snapshot()
    assert diagnostics["drawable_copy_frames"] == 1
    assert diagnostics["drawable_copy_pixels"] == 5_000
    assert diagnostics["mip_generation_frames"] == 1
    assert diagnostics["mip_generation_source_pixels"] == 5_000
    assert diagnostics["warp_dispatch_pixels"] == expected_dispatch_pixels
    assert diagnostics["warp_dispatch_pixels"] < diagnostics["mip_generation_source_pixels"]


def test_crisp_shell_skips_mip_generation_and_samples_input_texture(monkeypatch):
    """A fill-less pressure scar should not travel through the material mip path."""

    class FakeBuffer:
        def __init__(self, data_or_length):
            if isinstance(data_or_length, bytes):
                self._raw = ctypes.create_string_buffer(data_or_length)
            else:
                self._raw = ctypes.create_string_buffer(int(data_or_length))

        def contents(self):
            return ctypes.addressof(self._raw)

    class FakeTexture:
        def __init__(self, width, height, label):
            self._width = width
            self._height = height
            self.label = label

        def width(self):
            return self._width

        def height(self):
            return self._height

    class FakeTextureDescriptor:
        def __init__(self, width=0, height=0, mipmapped=False):
            self.width = width
            self.height = height
            self.mipmapped = mipmapped

        @classmethod
        def texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
            cls, _fmt, width, height, mipmapped
        ):
            return cls(width, height, mipmapped)

        def setUsage_(self, _usage):
            return None

    fake_objc = types.ModuleType("objc")
    fake_objc.lookUpClass = lambda name: FakeTextureDescriptor
    monkeypatch.setitem(sys.modules, "objc", fake_objc)

    class FakeDevice:
        def __init__(self):
            self.created_mipmapped = []

        def newTextureWithDescriptor_iosurface_plane_(self, desc, _surface, _plane):
            return FakeTexture(desc.width, desc.height, "input")

        def newTextureWithDescriptor_(self, desc):
            self.created_mipmapped.append(desc.mipmapped)
            return FakeTexture(desc.width, desc.height, "output")

        def newBufferWithLength_options_(self, length, _options):
            return FakeBuffer(length)

        def newBufferWithBytes_length_options_(self, data, _length, _options):
            return FakeBuffer(data)

    class FakeBlitEncoder:
        def __init__(self):
            self.mipmap_calls = 0

        def copyFromTexture_toTexture_(self, *_args):
            return None

        def copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_(
            self, *_args
        ):
            return None

        def generateMipmapsForTexture_(self, _texture):
            self.mipmap_calls += 1

        def endEncoding(self):
            return None

    class FakeComputeEncoder:
        def __init__(self):
            self.texture0 = None

        def setComputePipelineState_(self, _pipeline):
            return None

        def setTexture_atIndex_(self, texture, index):
            if index == 0:
                self.texture0 = texture

        def setBuffer_offset_atIndex_(self, _buffer, _offset, _index):
            return None

        def dispatchThreads_threadsPerThreadgroup_(self, _grid, _threadgroup):
            return None

        def endEncoding(self):
            return None

    class FakeCommandBuffer:
        def __init__(self):
            self.blit_encoder = FakeBlitEncoder()
            self.compute_encoder = FakeComputeEncoder()

        def blitCommandEncoder(self):
            return self.blit_encoder

        def computeCommandEncoder(self):
            return self.compute_encoder

        def presentDrawable_(self, _drawable):
            return None

        def commit(self):
            return None

    class FakeCommandQueue:
        def __init__(self):
            self.command_buffers = []

        def commandBuffer(self):
            command_buffer = FakeCommandBuffer()
            self.command_buffers.append(command_buffer)
            return command_buffer

    class FakeDrawable:
        def texture(self):
            return FakeTexture(100, 50, "drawable")

    pipeline = metal_warp.MetalWarpPipeline.__new__(metal_warp.MetalWarpPipeline)
    pipeline._device = FakeDevice()
    pipeline._command_queue = FakeCommandQueue()
    pipeline._pipeline = object()
    pipeline._mip_texture = None
    pipeline._mip_texture_size = None
    pipeline._accum_textures = [None, None]
    pipeline._accum_texture_size = None
    pipeline._accum_index = 0
    pipeline._accum_generation = 0
    pipeline._thread_exec_width = 8
    pipeline._max_tg_height = 8
    pipeline._params_buffer = FakeBuffer(metal_warp._WARP_PARAMS_SIZE)

    assert pipeline.warp_to_drawable(
        object(),
        FakeDrawable(),
        width=100,
        height=50,
        shell_config={
            "center_x": 50.0,
            "center_y": 25.0,
            "content_width_points": 20.0,
            "content_height_points": 10.0,
            "mip_blur_strength": 0.0,
        },
    )

    command_buffer = pipeline._command_queue.command_buffers[-1]
    assert True not in pipeline._device.created_mipmapped
    assert command_buffer.blit_encoder.mipmap_calls == 0
    assert command_buffer.compute_encoder.texture0.label == "input"
    assert pipeline.diagnostics_snapshot()["mip_generation_frames"] == 0
