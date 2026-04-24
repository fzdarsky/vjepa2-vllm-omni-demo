# tests/test_stage_models.py
"""Unit tests for V-JEPA stage models (encoder and predictor)."""

import pytest
import torch

from vllm_jepa.models import VJepaEncoder, VJepaPredictor
from vllm_jepa.models.encoder import EncoderConfig, TubeletEmbedding, PatchEmbedding
from vllm_jepa.models.predictor import (
    PredictorConfig,
    ActionEmbedding,
    AttentionPooler,
    MeanPooler,
    CLSPooler,
    PredictionOutput,
)


class TestTubeletEmbedding:
    """Tests for 3D tubelet embedding."""

    def test_tubelet_embedding_shape(self):
        """Test output shape of tubelet embedding."""
        embed = TubeletEmbedding(
            in_channels=3,
            embed_dim=256,
            patch_size=(2, 16, 16),
        )

        # Input: (B, C, T, H, W) = (2, 3, 16, 256, 256)
        x = torch.randn(2, 3, 16, 256, 256)
        out = embed(x)

        # Output: (B, num_patches, embed_dim)
        # num_patches = (16/2) * (256/16) * (256/16) = 8 * 16 * 16 = 2048
        assert out.shape == (2, 2048, 256)

    def test_tubelet_embedding_variable_channels(self):
        """Test tubelet embedding with stacked sensor channels."""
        # Stereo: 6 channels
        embed = TubeletEmbedding(
            in_channels=6,
            embed_dim=256,
            patch_size=(2, 16, 16),
        )

        x = torch.randn(2, 6, 16, 256, 256)
        out = embed(x)

        assert out.shape == (2, 2048, 256)


class TestPatchEmbedding:
    """Tests for 2D patch embedding."""

    def test_patch_embedding_shape(self):
        """Test output shape of patch embedding."""
        embed = PatchEmbedding(
            in_channels=3,
            embed_dim=256,
            patch_size=(14, 14),
        )

        # Input: (B, C, H, W)
        x = torch.randn(2, 3, 224, 224)
        out = embed(x)

        # Output: (B, num_patches, embed_dim)
        # num_patches = (224/14) * (224/14) = 16 * 16 = 256
        assert out.shape == (2, 256, 256)


class TestVJepaEncoder:
    """Tests for VJepaEncoder."""

    @pytest.fixture
    def encoder(self) -> VJepaEncoder:
        """Create a small encoder for testing."""
        config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            in_channels=3,
            num_frames=16,
            image_size=(256, 256),
        )
        return VJepaEncoder(config)

    def test_protocol_markers(self, encoder: VJepaEncoder):
        """Test that encoder has correct protocol markers."""
        assert encoder.supports_multimodal_raw_input_only is True
        assert encoder.is_attention_free is True
        assert encoder.is_pooling_model is True

    def test_forward_vjepa_profile(self, encoder: VJepaEncoder):
        """Test forward pass with V-JEPA profile."""
        tubelets = torch.randn(2, 3, 16, 256, 256)

        out = encoder(tubelets=tubelets, profile="vjepa")

        # Output: (B, num_patches + 1, embed_dim) - +1 for CLS token
        # num_patches = 2048 for these settings
        assert out.shape[0] == 2
        assert out.shape[2] == 256
        assert out.shape[1] > 1  # At least CLS + some patches

    def test_forward_clip_profile(self, encoder: VJepaEncoder):
        """Test forward pass with CLIP profile."""
        patches = torch.randn(2, 3, 256, 256)

        out = encoder(patches=patches, profile="clip")

        assert out.shape[0] == 2
        assert out.shape[2] == 256

    def test_forward_missing_input_raises(self, encoder: VJepaEncoder):
        """Test that missing input raises error."""
        with pytest.raises(ValueError, match="tubelets required"):
            encoder(profile="vjepa")

        with pytest.raises(ValueError, match="patches required"):
            encoder(profile="clip")

    def test_forward_unknown_profile_raises(self, encoder: VJepaEncoder):
        """Test that unknown profile raises error."""
        with pytest.raises(ValueError, match="Unknown profile"):
            encoder(tubelets=torch.randn(1, 3, 16, 256, 256), profile="unknown")

    def test_get_output_dim(self, encoder: VJepaEncoder):
        """Test get_output_dim method."""
        assert encoder.get_output_dim() == 256

    def test_from_pretrained(self):
        """Test from_pretrained class method."""
        encoder = VJepaEncoder.from_pretrained("dummy/path")
        assert isinstance(encoder, VJepaEncoder)


class TestActionEmbedding:
    """Tests for action embedding."""

    def test_action_embedding_shape(self):
        """Test output shape of action embedding."""
        embed = ActionEmbedding(
            action_dim=7,
            embed_dim=256,
        )

        action = torch.randn(2, 7)
        out = embed(action)

        assert out.shape == (2, 256)

    def test_action_embedding_broadcast(self):
        """Test action embedding with sequence broadcast."""
        embed = ActionEmbedding(
            action_dim=7,
            embed_dim=256,
        )

        action = torch.randn(2, 7)
        out = embed(action, seq_len=100)

        assert out.shape == (2, 100, 256)


class TestPoolers:
    """Tests for pooling modules."""

    def test_attention_pooler(self):
        """Test attention pooler."""
        pooler = AttentionPooler(embed_dim=256, num_heads=4)

        x = torch.randn(2, 100, 256)
        out = pooler(x)

        assert out.shape == (2, 256)

    def test_mean_pooler(self):
        """Test mean pooler."""
        pooler = MeanPooler()

        x = torch.randn(2, 100, 256)
        out = pooler(x)

        assert out.shape == (2, 256)
        # Verify it's actually the mean
        expected = x.mean(dim=1)
        assert torch.allclose(out, expected)

    def test_cls_pooler(self):
        """Test CLS pooler."""
        pooler = CLSPooler()

        x = torch.randn(2, 100, 256)
        out = pooler(x)

        assert out.shape == (2, 256)
        # Verify it's the first token
        assert torch.equal(out, x[:, 0])


class TestVJepaPredictor:
    """Tests for VJepaPredictor."""

    @pytest.fixture
    def predictor(self) -> VJepaPredictor:
        """Create a small predictor for testing."""
        config = PredictorConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            action_dim=7,
            action_embed_dim=64,
            num_classes=10,
            pooler_type="attention",
        )
        return VJepaPredictor(config)

    def test_protocol_markers(self, predictor: VJepaPredictor):
        """Test that predictor has correct protocol markers."""
        assert predictor.supports_multimodal_raw_input_only is True
        assert predictor.is_attention_free is True

    def test_forward_with_action(self, predictor: VJepaPredictor):
        """Test forward pass with action tensor."""
        latents = torch.randn(2, 100, 256)
        action = torch.randn(2, 7)

        out = predictor(latents=latents, action=action)

        assert isinstance(out, PredictionOutput)
        assert out.logits.shape == (2, 10)
        assert out.pooled.shape == (2, 256)
        assert out.predicted.shape == (2, 100, 256)

    def test_forward_without_action(self, predictor: VJepaPredictor):
        """Test forward pass with default zero action."""
        latents = torch.randn(2, 100, 256)

        out = predictor(latents=latents)

        assert isinstance(out, PredictionOutput)
        assert out.logits.shape == (2, 10)

    def test_forward_missing_latents_raises(self, predictor: VJepaPredictor):
        """Test that missing latents raises error."""
        with pytest.raises(ValueError, match="latents required"):
            predictor(action=torch.randn(2, 7))

    def test_different_pooler_types(self):
        """Test different pooler configurations."""
        for pooler_type in ["attention", "mean", "cls"]:
            config = PredictorConfig(
                embed_dim=256,
                num_heads=4,
                num_layers=1,
                pooler_type=pooler_type,
            )
            predictor = VJepaPredictor(config)

            latents = torch.randn(2, 100, 256)
            out = predictor(latents=latents)

            assert out.pooled.shape == (2, 256)

    def test_get_output_dim(self, predictor: VJepaPredictor):
        """Test get_output_dim method."""
        assert predictor.get_output_dim() == 256

    def test_get_num_classes(self, predictor: VJepaPredictor):
        """Test get_num_classes method."""
        assert predictor.get_num_classes() == 10

    def test_from_pretrained(self):
        """Test from_pretrained class method."""
        predictor = VJepaPredictor.from_pretrained("dummy/path")
        assert isinstance(predictor, VJepaPredictor)


class TestEncoderPredictorIntegration:
    """Integration tests for encoder → predictor flow."""

    def test_encoder_to_predictor_flow(self):
        """Test end-to-end encoder → predictor data flow."""
        # Create small models
        encoder_config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=16,
            image_size=(128, 128),  # Smaller for test speed
        )
        predictor_config = PredictorConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            action_dim=7,
            num_classes=10,
        )

        encoder = VJepaEncoder(encoder_config)
        predictor = VJepaPredictor(predictor_config)

        # Input video
        tubelets = torch.randn(2, 3, 16, 128, 128)
        action = torch.randn(2, 7)

        # Encode
        latents = encoder(tubelets=tubelets, profile="vjepa")

        # Predict
        output = predictor(latents=latents, action=action)

        assert output.logits.shape == (2, 10)

    def test_encoder_to_predictor_gradients(self):
        """Test that gradients flow through encoder → predictor."""
        encoder_config = EncoderConfig(
            embed_dim=64,
            num_heads=2,
            num_layers=1,
            patch_size=(2, 16, 16),
            num_frames=16,
            image_size=(64, 64),
        )
        predictor_config = PredictorConfig(
            embed_dim=64,
            num_heads=2,
            num_layers=1,
            action_dim=7,
            num_classes=10,
        )

        encoder = VJepaEncoder(encoder_config)
        predictor = VJepaPredictor(predictor_config)

        tubelets = torch.randn(1, 3, 16, 64, 64, requires_grad=True)
        action = torch.randn(1, 7)

        latents = encoder(tubelets=tubelets, profile="vjepa")
        output = predictor(latents=latents, action=action)

        # Compute loss and backprop
        loss = output.logits.sum()
        loss.backward()

        # Verify gradients exist
        assert tubelets.grad is not None
        assert tubelets.grad.abs().sum() > 0


class TestStreamingModeIntegration:
    """Integration tests for streaming mode (frame-by-frame processing)."""

    def test_encoder_streaming_mode(self):
        """Test encoder in streaming mode (frame-by-frame)."""
        encoder_config = EncoderConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=1,
            patch_size=(2, 8, 8),
            num_frames=4,
            image_size=(32, 32),
        )
        encoder = VJepaEncoder(config=encoder_config, num_frames=4, stride=2)

        # Feed frames one by one
        results = []
        for i in range(8):  # Feed 8 frames
            frame = torch.randn(3, 32, 32)
            result = encoder(tensor=frame, pts_ns=i * 33_333_333)  # ~30fps
            results.append(result)

        # First 4 frames should return None (accumulating)
        for i in range(3):
            assert results[i] is None

        # 4th frame should trigger first encoding
        assert results[3] is not None
        assert "latents" in results[3]
        assert results[3]["latents"].shape[0] == 1  # Batch size 1

        # 6th frame should trigger second encoding (stride=2)
        assert results[5] is not None

    def test_encoder_streaming_with_actions(self):
        """Test encoder streaming mode with action metadata."""
        encoder_config = EncoderConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=1,
            patch_size=(2, 8, 8),
            num_frames=4,
            image_size=(32, 32),
        )
        encoder = VJepaEncoder(config=encoder_config, num_frames=4, stride=2)

        # Feed frames with actions
        for i in range(4):
            frame = torch.randn(3, 32, 32)
            action = torch.randn(7)
            action_meta = {"action": action}
            result = encoder(
                tensor=frame,
                pts_ns=i * 33_333_333,
                action_meta=action_meta,
            )

        # Result should include actions
        assert result is not None
        assert "actions" in result

    def test_encoder_reset_clears_buffer(self):
        """Test that reset() clears the frame buffer."""
        encoder_config = EncoderConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=1,
            patch_size=(2, 8, 8),
            num_frames=4,
            image_size=(32, 32),
        )
        encoder = VJepaEncoder(config=encoder_config, num_frames=4, stride=2)

        # Add some frames
        for i in range(2):
            encoder(tensor=torch.randn(3, 32, 32), pts_ns=i * 33_333_333)

        assert encoder.frame_buffer.frame_count == 2

        # Reset
        encoder.reset()

        assert encoder.frame_buffer.frame_count == 0

    def test_streaming_to_predictor_flow(self):
        """Test complete streaming flow: frames → encoder → predictor."""
        # Small encoder
        encoder_config = EncoderConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=1,
            patch_size=(2, 8, 8),
            num_frames=4,
            image_size=(32, 32),
        )
        encoder = VJepaEncoder(config=encoder_config, num_frames=4, stride=2)

        # Small predictor
        predictor_config = PredictorConfig(
            embed_dim=128,
            num_heads=4,
            num_layers=1,
            action_dim=7,
            num_classes=10,
        )
        predictor = VJepaPredictor(predictor_config)

        # Simulate streaming frames
        predictions = []
        for i in range(8):
            frame = torch.randn(3, 32, 32)
            result = encoder(tensor=frame, pts_ns=i * 33_333_333)

            if result is not None:
                # Got latents, run predictor
                latents = result["latents"]
                actions = result.get("actions")
                prediction = predictor(latents=latents, actions=actions)
                predictions.append(prediction)

        # Should have multiple predictions due to stride=2
        assert len(predictions) >= 2

        # Each prediction should have logits
        for pred in predictions:
            assert pred.logits.shape == (1, 10)

    def test_streaming_continuous_inference(self):
        """Test continuous inference with overlapping clips."""
        encoder_config = EncoderConfig(
            embed_dim=64,
            num_heads=2,
            num_layers=1,
            patch_size=(2, 8, 8),
            num_frames=4,
            image_size=(32, 32),
        )
        encoder = VJepaEncoder(config=encoder_config, num_frames=4, stride=2)

        predictor_config = PredictorConfig(
            embed_dim=64,
            num_heads=2,
            num_layers=1,
        )
        predictor = VJepaPredictor(predictor_config)

        # Simulate 30 frames (~1 second at 30fps)
        num_frames = 30
        inference_count = 0

        for i in range(num_frames):
            frame = torch.randn(3, 32, 32)
            result = encoder(tensor=frame, pts_ns=i * 33_333_333)

            if result is not None:
                latents = result["latents"]
                predictor(latents=latents)
                inference_count += 1

        # With num_frames=4 and stride=2, should get:
        # First inference at frame 3 (0-indexed), then every 2 frames
        # For 30 frames: frames 3, 5, 7, ..., 29 = 14 inferences
        expected_inferences = (num_frames - encoder_config.num_frames) // encoder.frame_buffer.stride + 1
        assert inference_count == expected_inferences
