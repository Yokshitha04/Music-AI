# Music AI Generator 🎵

A Streamlit-based web application that generates music based on emotions using the Hugging Face API and MusicGen models.

## Features

- 🎭 **Emotion-based Generation**: Select from 6 different emotions (Happy, Sad, Calm, Energetic, Romantic, Dark)
- 🎹 **Custom Prompts**: Write custom music descriptions for more control
- 🤖 **Multiple Models**: Choose from different MusicGen models for varying quality and speed
- 📥 **Download**: Save generated music as WAV files

## Prerequisites

- Python 3.8+
- Hugging Face API Key ([Get it here](https://huggingface.co/settings/tokens))

## Installation

1. Clone or create the project directory:
```bash
cd music_ai
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up your environment variables:
```bash
cp .env.example .env
# Edit .env and add your HF_API_KEY
```

## Usage

1. Start the Streamlit app:
```bash
streamlit run app.py
```

2. Open your browser to `http://localhost:8501`

3. Enter your Hugging Face API key in the sidebar

4. Select an emotion or enter a custom prompt

5. Click "Generate Music" and wait for the audio to be generated

## Project Structure

```
music_ai/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.example          # Example environment configuration
├── .gitignore            # Git ignore file
├── src/
│   └── hf_client.py     # Hugging Face API client
└── README.md             # This file
```

## Configuration

### Environment Variables

- `HF_API_KEY`: Your Hugging Face API token

### Available Models

- `facebook/musicgen-medium` (Recommended - good balance)
- `facebook/musicgen-small` (Faster)
- `facebook/musicgen-large` (Higher quality)

## Troubleshooting

- **API Key Error**: Make sure your HF API key is valid and has proper permissions
- **Model Not Found**: Ensure the model exists and you have access to it
- **Generation Timeout**: Large models may take longer; consider using smaller models

## Future Enhancements

- [ ] Support for more music styles and genres
- [ ] Audio visualization and waveform display
- [ ] History of generated music
- [ ] Batch generation capabilities
- [ ] Integration with more music generation APIs

## License

MIT

## Support

For issues or questions, please refer to the [Hugging Face Documentation](https://huggingface.co/docs)
