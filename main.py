import tempfile
import streamlit as st
from PIL import Image
from narrator import load_model, generate_caption, text_to_speech

st.set_page_config(page_title="Smart Image Narrator", page_icon="🖼️", layout="centered")

st.title("Smart Image Narrator")
st.write("Upload an image and let AI describe it — then listen to the narration.")


@st.cache_resource(show_spinner="Loading AI model (first run only)...")
def get_model():
    return load_model()


uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_container_width=True)

    user_context = st.text_input(
        "Additional context (optional)",
        placeholder="e.g. this is a photo from my trip to Japan"
    )

    if st.button("Narrate Image", type="primary"):
        processor, model = get_model()

        with st.spinner("Generating caption..."):
            caption = generate_caption(image, processor, model, user_context)

        st.success(f"**Caption:** {caption}")

        with st.spinner("Converting to speech..."):
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    audio_path = tmp.name
                text_to_speech(caption, output_path=audio_path)
                with open(audio_path, "rb") as f:
                    st.audio(f.read(), format="audio/mpeg")
            except Exception as e:
                st.error(f"Text-to-speech failed: {e}")
