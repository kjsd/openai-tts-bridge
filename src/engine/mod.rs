use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::config::Config;
use crate::error::AppError;
use crate::settings::CompiledSettings;

pub mod irodori;
pub mod zonos2;
pub mod zonos_v1;

pub use irodori::IrodoriEngine;
pub use zonos2::ZonosEngine;
pub use zonos_v1::ZonosV1Engine;

#[derive(Debug, Clone, Default)]
pub struct SynthesisRequest {
    /// Raw input text (may contain emotion/audio tags)
    pub text: String,
    /// Target voice name or speaker identifier
    pub voice: Option<String>,
    /// Optional raw custom speaker reference audio bytes (from enrolled upload or decoded base64)
    pub custom_speaker_audio_bytes: Option<Vec<u8>>,
    /// Optional base64 encoded speaker audio
    pub custom_speaker_audio_base64: Option<String>,
    /// User-specified base speed factor (defaults to 1.0)
    pub speed: Option<f32>,
    /// Requested response format (e.g. "wav")
    pub response_format: Option<String>,
    /// Optional language code ("ja", "en-us", etc.)
    pub language: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SynthesisResult {
    /// 16-bit PCM WAV audio bytes
    pub audio_bytes: Vec<u8>,
    /// MIME content-type (e.g. "audio/wav")
    pub content_type: String,
    /// Emotion/action tags detected during processing
    pub detected_tags: Vec<String>,
    /// Final text processed by the engine (for logging/debug)
    pub processed_text: String,
}

#[derive(Debug)]
pub struct PcmStreamResult {
    /// Output PCM16 sample rate in Hz (e.g. 44100 for Zonos 2, 24000 for Irodori-TTS)
    pub sample_rate: u32,
    /// Emotion/action tags detected during processing
    pub detected_tags: Vec<String>,
    /// Final text processed by the engine
    pub processed_text: String,
    /// Incremental stream of `s16le` mono PCM byte chunks
    pub receiver: tokio::sync::mpsc::Receiver<Result<bytes::Bytes, std::io::Error>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewResult {
    /// Canonical engine identifier ("zonos", "zonos2", "irodori")
    pub engine: String,
    /// Final normalized prompt/text sent to the engine
    pub processed_text: String,
    /// Sentence chunks (1 chunk for Zonos2/Irodori, N chunks for Zonos v0.1)
    pub chunks: Vec<String>,
    /// Detected emotion / audio tags
    pub detected_tags: Vec<String>,
    /// Engine-specific acoustic/emotion parameters for inspection in Web UI
    pub parameters: serde_json::Value,
}

#[async_trait]
pub trait TtsEngine: Send + Sync {
    /// Engine identifier name ("zonos", "zonos2", "irodori")
    fn name(&self) -> &'static str;

    /// Default model name for this engine
    fn default_model(&self) -> &str;

    /// Dry-run text normalization and tag/parameter resolution without hitting GPU backend
    fn preview(
        &self,
        req: &SynthesisRequest,
        settings: &CompiledSettings,
    ) -> Result<PreviewResult, AppError>;

    /// Synthesize speech from request (buffered WAV)
    async fn synthesize(&self, req: SynthesisRequest) -> Result<SynthesisResult, AppError>;

    /// Synthesize speech as an incremental `s16le` PCM stream (`response_format: "pcm"`).
    /// Engines without native token streaming automatically fall back to stripping their WAV output.
    async fn synthesize_pcm_stream(
        &self,
        req: SynthesisRequest,
    ) -> Result<PcmStreamResult, AppError> {
        let res = self.synthesize(req).await?;
        let (sample_rate, pcm_bytes) =
            crate::audio::extract_wav_pcm16_and_rate(&res.audio_bytes)
                .map_err(AppError::AudioConversionError)?;
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        if !pcm_bytes.is_empty() {
            let _ = tx.send(Ok(bytes::Bytes::from(pcm_bytes))).await;
        }
        Ok(PcmStreamResult {
            sample_rate,
            detected_tags: res.detected_tags,
            processed_text: res.processed_text,
            receiver: rx,
        })
    }

    /// Health check for the backend engine
    async fn health_check(&self) -> Result<(), AppError>;
}

/// Factory function to instantiate a standalone TTS engine from bootstrap `Config`
pub fn create_engine(config: &Config) -> Result<Arc<dyn TtsEngine>, AppError> {
    match config.tts_engine.trim().to_lowercase().as_str() {
        "zonos" | "zonos-v0.1" | "zonos_v1" | "zonos1" | "zonos-1" => {
            Ok(Arc::new(ZonosV1Engine::new(config)?))
        }
        "zonos2" | "zonos-2" | "zonos_2" => Ok(Arc::new(ZonosEngine::new(config)?)),
        "irodori" | "irodori-tts" => Ok(Arc::new(IrodoriEngine::new(config)?)),
        other => Err(AppError::BadRequest(format!(
            "Unsupported TTS engine: '{}'. Supported engines: 'zonos', 'zonos2', 'irodori'",
            other
        ))),
    }
}
