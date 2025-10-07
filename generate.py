import librosa
import numpy as np
from moviepy import VideoClip, AudioFileClip, VideoFileClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops


# ========== DEFAULT CONFIGURATION ==========
# Font configuration - Change these to customize fonts!
DEFAULT_TITLE_FONT_PATH = "resources/BebasNeue-Regular.ttf"
DEFAULT_TITLE_FONT_SIZE = 104
DEFAULT_SUBTITLE_FONT_PATH = "resources/BebasNeue-Regular.ttf"
DEFAULT_SUBTITLE_FONT_SIZE = 40
DEFAULT_OVERLAY_PATH = "resources/overlay.mp4"

# Video parameters
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_FPS = 60
DEFAULT_BITRATE = "8000k"
# ==========================================


# Global variables for frame generation
_low_bands = None
_high_bands = None
_overall_energy = None
_bg_img_original = None
_sr = None
_hop_length = 512
_config = None


def compute_band_means(freq_data: np.ndarray, band_target: int) -> np.ndarray:
    """Return averaged magnitude per band without ever creating empty slices."""
    if freq_data.size == 0:
        return np.zeros((0, freq_data.shape[1]))
    band_count = max(1, min(band_target, freq_data.shape[0]))
    splits = np.array_split(freq_data, band_count, axis=0)
    bands = [chunk.mean(axis=0) if chunk.size else np.zeros(freq_data.shape[1]) for chunk in splits]
    return np.vstack(bands)


def normalize_bands(bands: np.ndarray, scale: float = 100.0) -> np.ndarray:
    bands = np.nan_to_num(bands)
    if bands.size == 0:
        return bands
    max_val = np.nanmax(bands)
    if not np.isfinite(max_val) or max_val <= 0:
        return np.zeros_like(bands)
    return bands / max_val * scale


def draw_waveform_polygons(draw, points_low, points_high, width, height, flip_horizontal=False, flip_vertical=False):
    """
    Draw waveform polygons with optional flipping.
    
    Args:
        draw: ImageDraw object
        points_low: List of (x, y) points for low frequency band
        points_high: List of (x, y) points for high frequency band
        width: Video width
        height: Video height
        flip_horizontal: If True, flip horizontally
        flip_vertical: If True, flip vertically
    """
    # Apply transformations to points
    def transform_point(x, y):
        if flip_horizontal:
            x = width - x
        if flip_vertical:
            y = height - y
        return (x, y)
    
    # Determine the base y position based on vertical flip
    base_y_position = 0 if flip_vertical else height
    
    # Transform low frequency points (exclude the two corner points)
    transformed_low = [transform_point(x, y) for x, y in points_low[:-2]]
    # Add correct corners based on orientation
    if flip_horizontal:
        transformed_low.append((0, base_y_position))      # Bottom-left becomes top-left when flipped
        transformed_low.append((width, base_y_position))  # Bottom-right becomes top-right when flipped
    else:
        transformed_low.append((width, base_y_position))  # Bottom-right
        transformed_low.append((0, base_y_position))      # Bottom-left
    
    # Transform high frequency points (exclude the two corner points)
    transformed_high = [transform_point(x, y) for x, y in points_high[:-2]]
    # Add correct corners based on orientation
    if flip_horizontal:
        transformed_high.append((0, base_y_position))
        transformed_high.append((width, base_y_position))
    else:
        transformed_high.append((width, base_y_position))
        transformed_high.append((0, base_y_position))
    
    # Draw polygons
    draw.polygon(transformed_low, fill=(255, 255, 255, 70))
    draw.polygon(transformed_high, fill=(255, 255, 255, 65))


def make_frame(t, config):
    """Generate a single frame at time t"""
    global _low_bands, _high_bands, _overall_energy, _bg_img_original, _sr, _hop_length
    
    width = config['width']
    height = config['height']
    title = config['title']
    subtitle = config['subtitle']
    
    # Calculate which audio frame we're at
    audio_frame = int(t * _sr / _hop_length)
    if audio_frame >= _low_bands.shape[1]:
        audio_frame = _low_bands.shape[1] - 1
    
    # Calculate zoom based on audio energy (1.0 to 1.15x zoom)
    energy = _overall_energy[audio_frame]
    zoom_factor = 1.0 + (energy * 0.05)
    
    # Calculate zoomed dimensions
    zoomed_width = int(width * zoom_factor)
    zoomed_height = int(height * zoom_factor)
    
    # Resize background with zoom
    bg_img = _bg_img_original.resize((zoomed_width, zoomed_height), Image.Resampling.LANCZOS)
    
    # Crop to center (to maintain original dimensions)
    left = (zoomed_width - width) // 2
    top = (zoomed_height - height) // 2
    bg_img = bg_img.crop((left, top, left + width, top + height))
    
    # Add dark overlay for better contrast
    overlay = Image.new('RGBA', (width, height), (0, 0, 0, 100))
    frame = Image.alpha_composite(bg_img.convert('RGBA'), overlay)
    
    # Get current band values
    current_low = _low_bands[:, audio_frame]
    current_high = _high_bands[:, audio_frame]
    
    # Create base points for waveforms (from bottom)
    curve_height_scale = 2.5
    base_y = height
    
    n_bands_low = _low_bands.shape[0]
    n_bands_high = _high_bands.shape[0]
    
    # Generate base points (bottom-left to bottom-right)
    points_low = []
    for i in range(n_bands_low):
        x = int(i * width / n_bands_low)
        y = base_y - int(current_low[i] * curve_height_scale)
        points_low.append((x, y))
    points_low.append((width, base_y))  # Bottom-right corner
    points_low.append((0, base_y))      # Bottom-left corner
    
    points_high = []
    for i in range(n_bands_high):
        x = int(i * width / n_bands_high)
        y = base_y - int(current_high[i] * curve_height_scale * 1.3)
        points_high.append((x, y))
    points_high.append((width, base_y))  # Bottom-right corner
    points_high.append((0, base_y))      # Bottom-left corner
    
    # Draw all four orientations efficiently
    wave_layers = []
    flip_configs = [
        (False, False),  # Original (bottom)
        (True, False),   # Horizontal flip (bottom)
        (False, True),   # Vertical flip (top)
        (True, True)     # Both flips (top)
    ]
    
    for flip_h, flip_v in flip_configs:
        wave_layer = Image.new('RGBA', (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(wave_layer)
        draw_waveform_polygons(draw, points_low, points_high, width, height, flip_h, flip_v)
        wave_layers.append(wave_layer)
    
    # Composite all wave layers onto frame
    for wave_layer in wave_layers:
        frame = Image.alpha_composite(frame, wave_layer)
    
    # Convert to RGB for text drawing
    frame = frame.convert('RGB')
    draw = ImageDraw.Draw(frame)
    
    # Add title text (NO shadows, centered vertically)
    try:
        title_font = ImageFont.truetype(config['title_font_path'], config['title_font_size'])
        subtitle_font = ImageFont.truetype(config['subtitle_font_path'], config['subtitle_font_size'])
    except OSError:
        title_font = ImageFont.load_default(90)
        subtitle_font = ImageFont.load_default(22)
    
    # Title - white, centered
    bbox = draw.textbbox((0, 0), title, font=title_font)
    title_width = bbox[2] - bbox[0]
    title_height = bbox[3] - bbox[1]
    
    # Subtitle dimensions for spacing calculation
    subtitle_bbox = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    subtitle_width = subtitle_bbox[2] - subtitle_bbox[0]
    subtitle_height = subtitle_bbox[3] - subtitle_bbox[1]
    
    # Calculate vertical centering
    gap = 50  # Gap between title and subtitle
    total_text_height = title_height + gap + subtitle_height
    start_y = (height - total_text_height) // 2
    
    title_x = (width - title_width) // 2
    title_y = start_y
    
    # Calculate subtitle position with offset to the right
    subtitle_offset = 50  # Pixels to offset subtitle to the right
    subtitle_x = (width - subtitle_width) // 2 + subtitle_offset
    subtitle_y = title_y + title_height + gap
    
    # Draw white box behind subtitle with triangular extension
    box_gap = 15  # Gap from subtitle text
    triangle_extension = 50  # How far the triangles extend
    
    box_y_offset = 5
    box_x1 = subtitle_x - box_gap
    box_y1 = subtitle_y - box_gap + box_y_offset
    box_x2 = title_x + title_width + box_gap - (triangle_extension / 2)  # Extend to end of title
    box_y2 = subtitle_y + subtitle_height + box_gap + box_y_offset
    
    # Calculate triangle points for left side
    left_triangle_points = [
        (box_x1, box_y1),  # Top left of box
        (box_x1 - triangle_extension, box_y1),  # Top point
        (box_x1, box_y2),  # Bottom left of box
    ]
    
    # Calculate triangle points for right side
    right_triangle_points = [
        (box_x2, box_y1),  # Top right of box
        (box_x2 + triangle_extension, box_y2),  # Top point
        (box_x2, box_y2),  # Bottom right of box
    ]
    
    draw.polygon(left_triangle_points, fill=(255, 255, 255))
    draw.polygon(right_triangle_points, fill=(255, 255, 255))
    
    draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=(255, 255, 255))
    
    # Draw title (no shadow, just white text)
    draw.text((title_x, title_y), title, font=title_font, fill=(255, 255, 255))
    
    # Draw subtitle (black on white box)
    draw.text((subtitle_x, subtitle_y), subtitle, font=subtitle_font, fill=(0, 0, 0))
    
    # POST-PROCESSING GLOW - Apply to entire frame
    glow = frame.filter(ImageFilter.GaussianBlur(radius=5))
    frame = Image.blend(frame, glow, alpha=0.4)
    
    # Convert to numpy array
    return np.array(frame)


def generateVideo(
    audio_path,
    bg_image_path,
    output_path,
    title,
    subtitle="No Copyright Music",
    overlay_path=DEFAULT_OVERLAY_PATH,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    fps=DEFAULT_FPS,
    bitrate=DEFAULT_BITRATE,
    title_font_path=DEFAULT_TITLE_FONT_PATH,
    title_font_size=DEFAULT_TITLE_FONT_SIZE,
    subtitle_font_path=DEFAULT_SUBTITLE_FONT_PATH,
    subtitle_font_size=DEFAULT_SUBTITLE_FONT_SIZE
):
    """
    Generate a music visualizer video with audio-reactive waveforms.
    
    Args:
        audio_path (str): Path to the audio file
        bg_image_path (str): Path to the background image
        output_path (str): Path where the output video will be saved
        title (str): Main title text to display
        subtitle (str): Subtitle text to display (default: "No Copyright Music")
        overlay_path (str): Path to the overlay video (default: resources/overlay.mp4)
        width (int): Video width in pixels (default: 1920)
        height (int): Video height in pixels (default: 1080)
        fps (int): Frames per second (default: 60)
        bitrate (str): Video bitrate (default: "8000k")
        title_font_path (str): Path to title font file
        title_font_size (int): Title font size
        subtitle_font_path (str): Path to subtitle font file
        subtitle_font_size (int): Subtitle font size
    
    Returns:
        str: Path to the generated video file
    """
    global _low_bands, _high_bands, _overall_energy, _bg_img_original, _sr, _hop_length
    
    # Store configuration
    config = {
        'width': width,
        'height': height,
        'fps': fps,
        'bitrate': bitrate,
        'title': title,
        'subtitle': subtitle,
        'title_font_path': title_font_path,
        'title_font_size': title_font_size,
        'subtitle_font_path': subtitle_font_path,
        'subtitle_font_size': subtitle_font_size
    }
    
    print("Loading audio...")
    y, sr = librosa.load(audio_path)
    _sr = sr

    # Compute spectrogram for visualization
    print("Computing spectrogram...")
    n_fft = 2048
    D = librosa.stft(y, n_fft=n_fft, hop_length=_hop_length)
    magnitude = np.abs(D)

    # Create two frequency bands for dual overlay
    target_n_bands_low = 4096  # More bands for smoother curve
    target_n_bands_high = 4096

    # Low frequencies (bass/mids)
    low_freq_size = magnitude.shape[0] // 4
    low_freq_section = magnitude[:low_freq_size]
    low_bands = compute_band_means(low_freq_section, target_n_bands_low)

    # High frequencies (treble)
    high_freq_start = magnitude.shape[0] // 4
    high_freq_section = magnitude[high_freq_start:]
    high_bands = compute_band_means(high_freq_section, target_n_bands_high)

    # Normalize
    low_bands = normalize_bands(low_bands, 100)
    high_bands = normalize_bands(high_bands, 100)
    _low_bands = low_bands
    _high_bands = high_bands

    # Calculate overall energy for background zoom
    overall_energy = magnitude.mean(axis=0)
    overall_energy = overall_energy / overall_energy.max()
    _overall_energy = overall_energy

    # Load background image (larger for zoom effect)
    print("Loading background image...")
    bg_img_original = Image.open(bg_image_path)
    _bg_img_original = bg_img_original

    # Calculate duration
    duration = librosa.get_duration(y=y, sr=sr)

    print(f"\nTotal duration: {duration:.1f}s")
    print("Rendering video...\n")

    # Create video clip
    video = VideoClip(lambda t: make_frame(t, config), duration=duration)
    
    # Load audio
    audio = AudioFileClip(audio_path)
    
    # Load and loop overlay - manually concatenate clips
    overlay_video = VideoFileClip(overlay_path)
    
    # Loop overlay by concatenating copies
    if overlay_video.duration < duration:
        num_loops = int(np.ceil(duration / overlay_video.duration))
        overlay_video = concatenate_videoclips([overlay_video] * num_loops)
    
    # Trim overlay to exact duration
    overlay_video = overlay_video.subclipped(0, duration)
    
    # Blend overlay with base video
    def blend_with_overlay(get_frame_base, get_frame_overlay):
        def make_composite_frame(t):
            base = get_frame_base(t)
            over = get_frame_overlay(t)
            
            base_img = Image.fromarray(base.astype('uint8'))
            over_img = Image.fromarray(over.astype('uint8'))
            
            result = ImageChops.screen(base_img, over_img)
            return np.array(result)
        return make_composite_frame
    
    final_video = VideoClip(
        blend_with_overlay(video.get_frame, overlay_video.get_frame),
        duration=duration
    )
    final_video = final_video.with_audio(audio)
    
    # Write final output
    print(f"Writing video to {output_path}...")
    final_video.write_videofile(
        output_path,
        fps=fps,
        codec='libx264',
        audio_codec='aac',
        preset='medium',
        bitrate=bitrate
    )

    print("Done!")
    return output_path


# Example usage when run as script
if __name__ == '__main__':
    audio_path = "songs/Cybernetic_Pulse.mp3"
    bg_image_path = "backgrounds/thick-clouds-in-a-futuristic-city-ketlpajwjhs7ky2h.jpg"
    output_path = "videos/cybernetic_pulse_visualizer.mp4"
    title = "Cybernetic Pulse"
    
    generateVideo(audio_path, bg_image_path, output_path, title)