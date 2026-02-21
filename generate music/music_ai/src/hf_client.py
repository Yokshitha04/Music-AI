import os
import requests
from huggingface_hub import InferenceClient
import librosa
import numpy as np
import io
import soundfile as sf

class HuggingFaceClient:
    def __init__(self, api_key=None):
        # Use provided API key or get from environment
        self.api_key = api_key or os.getenv("HF_API_KEY")
        if not self.api_key:
            raise ValueError("API key must be provided or set as HF_API_KEY environment variable")
        self.client = InferenceClient(api_key=self.api_key)
        self.sample_rate = 16000
        
        # Emotion to prompt mapping
        self.emotion_prompts = {
            "Happy": "upbeat, cheerful, energetic pop music with bright instruments",
            "Sad": "melancholic, slow, emotional piano and strings",
            "Calm": "peaceful, relaxing ambient music with soft pads",
            "Energetic": "intense, fast-paced electronic dance music",
            "Romantic": "smooth, sensual jazz with romantic strings",
            "Dark": "dark, ominous, mysterious electronic music",
            "Anger": "aggressive, intense, powerful heavy music",
            "Fear": "eerie, suspenseful, creepy atmospheric music",
            "Surprise": "unexpected, playful, quirky experimental music"
        }
    
    def get_emotion_prompt(self, emotion):
        """Get music prompt based on emotion"""
        return self.emotion_prompts.get(emotion, f"{emotion} music")
    
    def generate_music(self, model_id, prompt):
        """Generate music from text prompt"""
        try:
            # Use the provided model_id
            audio = self.client.text_to_speech(
                text=prompt,
                model_id=model_id
            )
            
            # Convert to wav bytes with proper sample rate
            if isinstance(audio, bytes):
                return audio
            elif isinstance(audio, np.ndarray):
                # Save numpy array as wav bytes
                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, audio, self.sample_rate, format='wav')
                return wav_buffer.getvalue()
            else:
                return audio
        except Exception as e:
            # Fallback: Create a simple tone based on prompt
            print(f"API Error: {str(e)}, using fallback...")
            audio = self.generate_fallback_audio(prompt)
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, audio, self.sample_rate, format='wav')
            return wav_buffer.getvalue()
    
    def generate_fallback_audio(self, prompt):
        """Generate unique audio tones for different emotions"""
        prompt_lower = prompt.lower()
        sr = self.sample_rate
        duration = 5
        t = np.linspace(0, duration, int(sr * duration))
        
        # Happy: Bright, upbeat, major scale
        if any(word in prompt_lower for word in ['happy', 'cheerful', 'bright', 'upbeat']):
            notes = [440, 494, 523, 587]  # A4, B4, C5, D5 (major scale)
            audio = np.zeros_like(t)
            beat_duration = duration / 4
            for i, note in enumerate(notes):
                start_idx = int(i * beat_duration * sr)
                end_idx = int((i + 1) * beat_duration * sr)
                t_segment = t[start_idx:end_idx] - t[start_idx]
                audio[start_idx:end_idx] = np.sin(2 * np.pi * note * t_segment) * 0.25
            audio += np.sin(2 * np.pi * 220 * t) * 0.1  # Add bass
            
        # Sad: Melancholic, slow, minor scale, minor frequencies
        elif any(word in prompt_lower for word in ['sad', 'melancholic', 'slow', 'emotional']):
            base_freq = 196  # G3
            notes = [196, 220, 247, 262]  # G3, A3, B3, C4 (minor scale)
            audio = np.zeros_like(t)
            beat_duration = duration / 4
            for i, note in enumerate(notes):
                start_idx = int(i * beat_duration * sr)
                end_idx = int((i + 1) * beat_duration * sr)
                t_segment = t[start_idx:end_idx] - t[start_idx]
                envelope = np.exp(-t_segment / (beat_duration / 2))  # Fade out
                audio[start_idx:end_idx] = np.sin(2 * np.pi * note * t_segment) * envelope * 0.25
        
        # Calm: Peaceful, sustained, soft
        elif any(word in prompt_lower for word in ['calm', 'peaceful', 'relaxing', 'ambient']):
            base_freq = 264  # C4
            audio = np.sin(2 * np.pi * base_freq * t) * 0.15
            audio += np.sin(2 * np.pi * base_freq * 1.5 * t) * 0.1  # Add harmonic
            audio += np.sin(2 * np.pi * base_freq * 2 * t) * 0.05  # Add higher harmonic
            # Gentle volume modulation
            modulation = 0.7 + 0.3 * np.sin(2 * np.pi * 0.5 * t)
            audio *= modulation
            
        # Energetic: Fast, intense, high energy
        elif any(word in prompt_lower for word in ['energetic', 'intense', 'fast', 'dance', 'electronic']):
            # Multiple overlapping high frequencies
            audio = np.sin(2 * np.pi * 880 * t) * 0.2  # A5
            audio += np.sin(2 * np.pi * 988 * t) * 0.15  # B5
            audio += np.sin(2 * np.pi * 1047 * t) * 0.15  # C6
            audio += np.sin(2 * np.pi * 440 * t) * 0.2  # A4 (base)
            # Pulsating effect
            pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)
            audio *= pulse
            audio *= 0.25
            
        # Romantic: Smooth, sensual, warm, flowing
        elif any(word in prompt_lower for word in ['romantic', 'smooth', 'sensual', 'jazz', 'strings']):
            # Blend of warm frequencies
            audio = np.sin(2 * np.pi * 330 * t) * 0.25  # E4
            audio += np.sin(2 * np.pi * 392 * t) * 0.2  # G4
            audio += np.sin(2 * np.pi * 494 * t) * 0.2  # B4
            # Slow vibrato
            vibrato = 1 + 0.05 * np.sin(2 * np.pi * 3 * t)
            audio *= vibrato
            # Smooth envelope
            envelope = np.sin(np.pi * t / duration) ** 0.5
            audio *= envelope * 0.3
            
        # Dark: Low, ominous, mysterious
        elif any(word in prompt_lower for word in ['dark', 'ominous', 'mysterious', 'evil', 'gothic']):
            # Low, dissonant frequencies
            audio = np.sin(2 * np.pi * 110 * t) * 0.3  # A2
            audio += np.sin(2 * np.pi * 147 * t) * 0.2  # D3
            audio += np.sin(2 * np.pi * 123 * t) * 0.15  # B2 (dissonant)
            # Slow modulation
            modulation = 0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * t)
            audio *= modulation * 0.25
            
        # Anger: Aggressive, harsh, intense dissonance
        elif any(word in prompt_lower for word in ['anger', 'aggressive', 'powerful', 'heavy']):
            # Harsh, high-energy dissonant tones
            audio = np.sin(2 * np.pi * 293 * t) * 0.25  # D4
            audio += np.sin(2 * np.pi * 349 * t) * 0.2  # F4
            audio += np.sin(2 * np.pi * 329 * t) * 0.2  # E4 (dissonant)
            audio += np.sin(2 * np.pi * 587 * t) * 0.15  # D5 (upper)
            # Aggressive amplitude modulation
            drive = 1 + 0.3 * np.sin(2 * np.pi * 6 * t)
            audio *= drive
            # Clip for distortion effect
            audio = np.clip(audio * 2, -0.3, 0.3)
            
        # Fear: Eerie, tremolo, dissonant
        elif any(word in prompt_lower for word in ['fear', 'eerie', 'creepy', 'suspenseful']):
            # Dissonant, tremolo effect
            audio = np.sin(2 * np.pi * 261 * t) * 0.25  # C4
            audio += np.sin(2 * np.pi * 277 * t) * 0.2  # C#4 (dissonant)
            # Tremolo effect
            tremolo = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 5 * t))
            audio *= tremolo * 0.3
            
        # Surprise: Staccato, rapid changes
        elif any(word in prompt_lower for word in ['surprise', 'unexpected', 'playful', 'quirky']):
            # Quick, staccato notes with rapid changes
            notes = [523, 587, 659, 587, 523, 659, 523, 587]  # C5, D5, E5 pattern
            audio = np.zeros_like(t)
            beat_duration = duration / len(notes)
            for i, note in enumerate(notes):
                start_idx = int(i * beat_duration * sr)
                end_idx = int((i + 1) * beat_duration * sr)
                t_segment = t[start_idx:end_idx] - t[start_idx]
                # Staccato envelope (quick attack, quick decay)
                envelope = np.exp(-10 * t_segment / beat_duration)
                audio[start_idx:end_idx] = np.sin(2 * np.pi * note * t_segment) * envelope * 0.3
        
        # Default fallback
        else:
            audio = np.sin(2 * np.pi * 330 * t) * 0.25
        
        return (audio * 0.8).astype(np.float32)
    
    def recognize_emotion(self, audio_data):
        """Recognize emotion from audio bytes"""
        try:
            result = self.client.audio_classification(
                data=audio_data,
                model="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
            )
            return result
        except Exception as e:
            raise Exception(f"Error detecting emotion: {str(e)}")
    
    def detect_emotion(self, audio_path):
        """Detect emotion from audio file"""
        try:
            with open(audio_path, "rb") as f:
                result = self.client.audio_classification(
                    audio=f,
                    model="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
                )
            return result
        except Exception as e:
            raise Exception(f"Error detecting emotion: {str(e)}")
