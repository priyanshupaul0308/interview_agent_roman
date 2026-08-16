"""Voice interview module for recording and transcribing audio."""

import os
import time
from pathlib import Path
from typing import Optional

# Graceful import of optional audio dependencies
# These may not be available in all environments (e.g. CI without PortAudio)
try:
    import sounddevice as sd
    import numpy as np
    from scipy.io.wavfile import write as wav_write
    _HAS_AUDIO = True
except (ImportError, OSError):  # pragma: no cover
    sd = None
    np = None
    wav_write = None
    _HAS_AUDIO = False

try:
    from groq import Groq
    _HAS_GROQ = True
except ImportError:  # pragma: no cover
    Groq = None
    _HAS_GROQ = False


class VoiceInterview:
    """Handles microphone recording and speech-to-text transcription via Groq."""

    def __init__(
        self,
        api_key: str,
        stt_model: str = "whisper-large-v3-turbo",
        temp_dir: str = "temp_audio",
    ):
        """Initialize the VoiceInterview handler.

        Args:
            api_key: Groq API key.
            stt_model: Speech-to-text model name.
            temp_dir: Directory for temporary audio files.
        """
        if not _HAS_GROQ:
            raise ImportError(
                "groq package is required for voice interviews. "
                "Install with: pip install groq"
            )
        self.api_key = api_key
        self.stt_model = stt_model
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.client = Groq(api_key=api_key)
        self._recording = False
        self._audio_buffer: list = []
        self._sample_rate = 16000
        self._channels = 1

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice InputStream."""
        if status:
            print(f"Audio status: {status}")
        if self._recording:
            self._audio_buffer.append(indata.copy())

    def record_audio(self) -> Optional[str]:
        """Record audio from microphone until user presses ENTER.

        Returns:
            Path to the saved WAV file, or None if recording failed.
        """
        if not _HAS_AUDIO:
            print("\nERROR: Audio recording libraries not installed.")
            print("Please install: pip install sounddevice scipy numpy")
            print("\nAdditionally, ensure PortAudio is available on your system.")
            return None

        self._audio_buffer = []
        self._recording = True

        try:
            # Verify at least one input device exists
            devices = sd.query_devices()
            input_devices = [d for d in devices if d.get("max_input_channels", 0) > 0]
            if not input_devices:
                print("\nERROR: No microphone input devices found.")
                return None

            stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype=np.float32,
                callback=self._audio_callback,
            )

            with stream:
                print("🎤  Recording... Speak your answer.")
                print("Press ENTER to stop recording.")
                try:
                    input()
                except (EOFError, KeyboardInterrupt):
                    pass

                self._recording = False
                # Small delay to capture trailing audio
                time.sleep(0.3)

            if not self._audio_buffer:
                print("\nERROR: No audio was captured.")
                return None

            # Concatenate audio buffers
            audio_data = np.concatenate(self._audio_buffer, axis=0)

            # Normalize to prevent clipping
            max_val = np.max(np.abs(audio_data))
            if max_val > 0:
                audio_data = audio_data / max_val * 0.9

            # Convert to int16 for WAV format
            audio_int16 = (audio_data * 32767).astype(np.int16)

            # Save to temporary WAV file
            temp_path = self.temp_dir / f"recording_{int(time.time())}.wav"
            wav_write(str(temp_path), self._sample_rate, audio_int16)
            return str(temp_path)

        except sd.PortAudioError as e:
            print(f"\nERROR: Microphone access failed — {e}")
            print("Please check that:")
            print("1. Your microphone is connected.")
            print("2. Microphone permissions are enabled.")
            print("3. No other application is blocking the microphone.")
            return None
        except PermissionError as e:
            print(f"\nERROR: Permission denied accessing microphone — {e}")
            return None
        except Exception as e:
            print(f"\nERROR: Recording failed — {e}")
            return None
        finally:
            self._recording = False

    def transcribe_audio(self, audio_path: str, language: str = "en") -> Optional[str]:
        """Transcribe audio file using Groq Speech-to-Text.

        Args:
            audio_path: Path to the audio file.
            language: Language code for transcription.

        Returns:
            Transcribed text, or None if transcription failed.
        """
        try:
            with open(audio_path, "rb") as audio_file:
                transcription = self.client.audio.transcriptions.create(
                    file=audio_file,
                    model=self.stt_model,
                    language=language,
                    response_format="json",
                )

            text = getattr(transcription, "text", "")
            if not text or not text.strip():
                return None
            return text.strip()

        except Exception as e:
            print(f"\nERROR: Transcription failed — {e}")
            return None

    def cleanup_audio(self, audio_path: str) -> None:
        """Delete temporary audio file after processing."""
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except Exception:
            pass