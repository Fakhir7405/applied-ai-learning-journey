import io

import streamlit as st

from generator import generate_image, list_gallery, save_to_gallery

st.set_page_config(
    page_title="Stable Diffusion Gallery",
    page_icon="🎨"
)

st.title("🎨 Stable Diffusion Mini Gallery")

st.write(
    "Week 10 — Day 1"
)

prompt = st.text_area(
    "Enter your image prompt:",
    placeholder="A cinematic astronaut standing on Mars at sunset..."
)

negative_prompt = st.text_input(
    "Negative prompt:",
    placeholder="blurry, distorted, low quality"
)

if st.button("🚀 Generate Image"):

    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating your image... this can take up to a minute."):
            try:
                image = generate_image(prompt, negative_prompt)
            except Exception as exc:
                st.error(str(exc))
            else:
                st.success("Image generated successfully!")

                st.write("**Prompt:**", prompt)
                st.write(
                    "**Negative Prompt:**",
                    negative_prompt or "None"
                )

                st.image(image, use_container_width=True)

                # Save to the on-disk gallery so it shows up below.
                save_to_gallery(image, prompt)

                # Offer a direct download of this generation.
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                st.download_button(
                    "⬇️ Download image",
                    data=buf.getvalue(),
                    file_name="generated_image.png",
                    mime="image/png",
                )

st.divider()
st.subheader("🖼️ Gallery")

gallery_images = list_gallery()

if not gallery_images:
    st.caption("Generated images will appear here.")
else:
    cols = st.columns(3)
    for i, path in enumerate(gallery_images):
        with cols[i % 3]:
            st.image(path, use_container_width=True)
