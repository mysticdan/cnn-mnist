import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from flax import nnx
import jax.numpy as jnp
from mnist_cnn_model import MnistCNN
import cv2
import orbax.checkpoint as ocp
import pathlib
from huggingface_hub import snapshot_download
import os
import tempfile

CANVAS_SIZE = 280 

st.set_page_config(
    page_title="MNIST Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

@st.cache_resource(show_spinner=False)
def load_model(name):
    try:
        current_dir = snapshot_download("mysticdan/cnn-mnist")
        model = MnistCNN(rngs=nnx.Rngs(0))
        dummy_input = jnp.ones((1, 28, 28, 1))
        _ = model(dummy_input)
        _, state_template = nnx.split(model)
        ckpt_dir = pathlib.Path(current_dir) / "checkpoints"
        checkpointer = ocp.PyTreeCheckpointer()
        state_loaded = checkpointer.restore(f"{ckpt_dir}/{name}", item=state_template)
        nnx.update(model, state_loaded)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

def preprocess_img(image):
    img = cv2.resize(image, (28, 28), interpolation=cv2.INTER_LINEAR)
    img = img[..., np.newaxis]
    st.image(img, caption="Processed (28x28)", width=50)
    return jnp.array(img, dtype=jnp.float32)

def predict_digit(model, img_array):
    logits = model(x=img_array[None, :])
    pred = int(jnp.argmax(logits, axis=1)[0])
    probs = nnx.softmax(logits)[0]
    with st.expander("View Model Logits"):
        st.write(logits)
    st.write(f"**Prediction:** {pred} (Confidence: {probs[pred]:.2%})")
    with st.expander("View All Probabilities"):
        for i, prob in enumerate(probs):
            st.write(f"Digit {i}: {prob:.4f} ({prob:.2%})")
    return pred

def main():
    st.title("🔢 MNIST Digit Recognizer")
    st.write("Draw a digit (0-9) below and click **Predict** to see the AI's prediction!")
    st.markdown("""
    ### Instructions:
    - Draw clearly in the canvas below
    - Use white strokes on the black background
    - Try to center your digit
    - Click 'Predict' when you're done drawing
    """)
    col1, col2 = st.columns([2, 1])
    
    with col1:
        canvas_result = st_canvas(
            fill_color="#000000",
            stroke_width=20,
            stroke_color="#FFFFFF",  
            background_color="#000000",
            height=CANVAS_SIZE,
            width=CANVAS_SIZE,
            drawing_mode="freedraw",
            key="canvas",
        )
    
    with col2:
        st.write("### Tips:")
        st.write("- Draw bold, clear digits")
        st.write("- Fill a good portion of the canvas")
        st.write("- Single digit only")
        st.write("- Center your drawing")
    
    with st.spinner("Loading model..."):
        try:
            model = load_model("mnist_cnn")
            st.success("Model loaded successfully!")
        except Exception as e:
            st.error(f"Failed to load model: {str(e)}")
            st.stop()
    
    if st.button("🎯 Predict", type="primary"):
        if canvas_result.image_data is not None:
            img_data = canvas_result.image_data
            if np.sum(img_data[:, :, :3]) > 0:  
                gray = np.mean(img_data[:, :, :3], axis=2).astype(np.uint8)
                st.write("### Original Drawing:")
                st.image(gray, caption="Your Drawing", width=100)
                st.write("### Preprocessing:")
                x = preprocess_img(gray)
                st.write("### Prediction Results:")
                pred = predict_digit(model, x)
                st.markdown(f"## 🎉 The digit is: **{pred}**")
            else:
                st.warning("⚠️ Please draw a digit first!")
        else:
            st.warning("⚠️ Canvas is empty. Please draw a digit first.")
    
    st.markdown("---")
    st.markdown("""
    **Model Details:**
    - CNN with >99% accuracy on MNIST
    - Built with JAX/Flax
    - Trained on 60,000 handwritten digits
    
    **Links:**
    - [🤗 Model](https://huggingface.co/mysticdan/cnn-mnist)
    - [📁 Source Code](https://github.com/mysticdan/cnn-mnist)
    """)

if __name__ == "__main__":
    main()