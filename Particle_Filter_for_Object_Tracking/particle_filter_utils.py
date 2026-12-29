import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from skimage import color


class Template:
    """Load a fresh RGB appearance model for one tracking run."""

    def __init__(self, path):
        with Image.open(path) as image:
            self.model = np.array(image.convert("RGB"))
            self.w, self.h = image.size


def video_frame_shape(path):
    """Return the video dimensions in NumPy order (height, width)."""
    with imageio.get_reader(path) as reader:
        width, height = reader.get_meta_data()["size"]
    return height, width


def window_bounds(state):
    """Convert (center_x, center_y, width, height) to half-open pixel bounds."""
    x, y, w, h = state
    w, h = round(w), round(h)
    left, top = round(x - w / 2), round(y - h / 2)
    return left, top, left + w, top + h


def extract_window(frame, state, template):
    """Crop a complete window and resize it to the template's resolution."""
    left, top, right, bottom = window_bounds(state)
    if not (0 <= left < right <= frame.shape[1] and 0 <= top < bottom <= frame.shape[0]):
        return None
    patch = frame[top:bottom, left:right]
    if patch.shape[:2] == (template.h, template.w):
        return patch
    return np.asarray(
        Image.fromarray(patch).resize((template.w, template.h), Image.Resampling.BILINEAR)
    )


def mean_squared_error(window, template):
    """Average over pixels and RGB channels, subtracting in floating point."""
    difference = np.subtract(window, template, dtype=np.float32)
    return np.mean(difference**2)


def cosine_distance(window, template):
    """One minus the cosine similarity of the two grayscale patches."""
    a, b = color.rgb2gray(window), color.rgb2gray(template)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0 if np.array_equal(a, b) else 1.0
    return 1 - np.clip(np.sum(a * b) / denominator, 0, 1)


def chi_squared(window, template, num_bins=8):
    """Sum the chi-squared distances between corresponding RGB histograms."""
    distance = 0.0
    for channel in range(3):
        a, _ = np.histogram(window[..., channel], bins=num_bins, range=(0, 256))
        b, _ = np.histogram(template[..., channel], bins=num_bins, range=(0, 256))
        distance += np.sum((a - b) ** 2 / np.maximum(a + b, 1))
    return distance


def visualize_particle_filter(img, particles, state, template):
    """Show the template and particles, adding the box after the first measurement."""
    pillow_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pillow_img, "RGBA")
    draw_particles(draw, particles)
    if state is not None:
        left, top, right, bottom = window_bounds(state)
        # Pillow includes the final pixel, unlike NumPy slices.
        draw.rectangle((left, top, right - 1, bottom - 1), outline=(0, 255, 0), width=2)
    pillow_img.paste(Image.fromarray(template.model.astype(np.uint8)), (0, 0))
    return np.asarray(pillow_img)


def draw_particles(draw, particles):
    # Small translucent dots keep the face visible as the particles concentrate.
    for x, y, *_ in particles:
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255, 255, 0, 190))


def track_video(path, tracker, output_path):
    """Write the annotated clip to disk one frame at a time."""
    with imageio.get_reader(path) as reader:
        with imageio.get_writer(output_path, fps=reader.get_meta_data()["fps"]) as writer:
            for index, frame in enumerate(reader):
                if index > 0:  # Show the initial particle cloud on frame 0.
                    tracker.update(frame)
                writer.append_data(
                    visualize_particle_filter(
                        frame, tracker.particles, tracker.state, tracker.measure_model.template
                    )
                )
