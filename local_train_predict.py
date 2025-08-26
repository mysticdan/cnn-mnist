import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from flax import nnx
import jax.numpy as jnp
from mnist_cnn_model import MnistCNN
import cv2
import orbax.checkpoint as ocp
import pathlib

CANVAS_SIZE = 280 

@st.cache_resource
def load_model(name):
    model = MnistCNN(rngs=nnx.Rngs(0))
    dummy_input = jnp.ones((1, 28, 28, 1))
    _ = model(dummy_input)
    _, state_template = nnx.split(model)
    current_dir = pathlib.Path.cwd()
    ckpt_dir = current_dir / "checkpoints"
    checkpointer = ocp.PyTreeCheckpointer()
    state_loaded = checkpointer.restore(f"{ckpt_dir}/{name}", item=state_template)
    nnx.update(model, state_loaded)
    return model

def preprocess_img(image):
    img = cv2.resize(image, (28, 28), interpolation=cv2.INTER_LINEAR)
    img = img[..., np.newaxis]
    st.image(img, caption="Processed (28x28)", width=50)
    return jnp.array(img, dtype=jnp.float32)

def predict_digit(model, img_array):
    logits =  model(x=img_array[None, :])
    pred = int(jnp.argmax(logits, axis=1)[0])
    st.write(logits)
    probs = nnx.softmax(logits)[0]
    st.write(f"**Prediction:** {pred} (Confidence: {probs[pred]:.2%})")
    return pred

def main():
    st.title("MNIST Digit Recognizer")
    st.write("Draw a digit (0-9) below and click **Predict**.")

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

    model = load_model("mnist_cnn")
    if st.button("Predict"):
        if canvas_result.image_data is not None:
            img_data = canvas_result.image_data
            gray = np.mean(img_data[:, :, :3], axis=2).astype(np.uint8)
            st.image(gray, caption="Original", width=100)
            x = preprocess_img(gray)
            pred = predict_digit(model, x)
            st.write(f"**Prediction:** {pred}")
        else:
            st.write("Please draw a digit first.")

if __name__ == "__main__":
    main()
