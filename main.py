import librosa
import numpy as np
from moviepy import VideoClip, AudioFileClip, VideoFileClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
from multiprocessing import Pool
import os


# ========== CONFIGURATION ==========
# Paths
audio_path = "songs/Cybernetic_Pulse.mp3"
bg_image_path = "backgrounds/thick-clouds-in-a-futuristic-city-ketlpajwjhs7ky2h.jpg"
output_path = "videos/cybernetic_pulse_visualizer.mp4"
overlay_path = "resources/overlay.mp4"

# Font configuration - Change these to customize fonts!
TITLE_FONT_PATH = "resources/BebasNeue-Regular.ttf"
TITLE_FONT_SIZE = 104
SUBTITLE_FONT_PATH = "resources/BebasNeue-Regular.ttf"
SUBTITLE_FONT_SIZE = 40

# Video parameters
width, height = 1920, 1080
fps = 60
duration = -1
bitrate = "8000k"

# Parallel rendering settings
NUM_SEGMENTS = 8  # Number of segments to render in parallel
# ===================================

# clear out temp segments directory
if os.path.exists("temp_segments"):
    for file in os.listdir("temp_segments"):
        os.remove(os.path.join("temp_segments", file))
    os.rmdir("temp_segments")


# Global variables that need to be accessible by worker processes
low_bands = None
high_bands = None
overall_energy = None
bg_img_original = None
sr = None
hop_length = 512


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


def draw_waveform_polygons(draw, points_low, points_high, flip_horizontal=False, flip_vertical=False):
    """
    Draw waveform polygons with optional flipping.
    
    Args:
        draw: ImageDraw object
        points_low: List of (x, y) points for low frequency band
        points_high: List of (x, y) points for high frequency band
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


def make_frame(t):
    # Calculate which audio frame we're at
    audio_frame = int(t * sr / hop_length)
    if audio_frame >= low_bands.shape[1]:
        audio_frame = low_bands.shape[1] - 1
    
    # Calculate zoom based on audio energy (1.0 to 1.15x zoom)
    energy = overall_energy[audio_frame]
    zoom_factor = 1.0 + (energy * 0.05)
    
    # Calculate zoomed dimensions
    zoomed_width = int(width * zoom_factor)
    zoomed_height = int(height * zoom_factor)
    
    # Resize background with zoom
    bg_img = bg_img_original.resize((zoomed_width, zoomed_height), Image.Resampling.LANCZOS)
    
    # Crop to center (to maintain original dimensions)
    left = (zoomed_width - width) // 2
    top = (zoomed_height - height) // 2
    bg_img = bg_img.crop((left, top, left + width, top + height))
    
    # Add dark overlay for better contrast
    overlay = Image.new('RGBA', (width, height), (0, 0, 0, 100))
    frame = Image.alpha_composite(bg_img.convert('RGBA'), overlay)
    
    # Get current band values
    current_low = low_bands[:, audio_frame]
    current_high = high_bands[:, audio_frame]
    
    # Create base points for waveforms (from bottom)
    curve_height_scale = 2.5
    base_y = height
    
    n_bands_low = low_bands.shape[0]
    n_bands_high = high_bands.shape[0]
    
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
        draw_waveform_polygons(draw, points_low, points_high, flip_h, flip_v)
        wave_layers.append(wave_layer)
    
    # Composite all wave layers onto frame
    for wave_layer in wave_layers:
        frame = Image.alpha_composite(frame, wave_layer)
    
    # Convert to RGB for text drawing
    frame = frame.convert('RGB')
    draw = ImageDraw.Draw(frame)
    
    # Add title text (NO shadows, centered vertically)
    try:
        title_font = ImageFont.truetype(TITLE_FONT_PATH, TITLE_FONT_SIZE)
        subtitle_font = ImageFont.truetype(SUBTITLE_FONT_PATH, SUBTITLE_FONT_SIZE)
    except OSError:
        title_font = ImageFont.load_default(90)
        subtitle_font = ImageFont.load_default(22)
    
    # Title - white, centered
    title = "Cybernetic Pulse"
    bbox = draw.textbbox((0, 0), title, font=title_font)
    title_width = bbox[2] - bbox[0]
    title_height = bbox[3] - bbox[1]
    
    # Subtitle dimensions for spacing calculation
    subtitle = "No Copyright Music"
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


def render_segment(args):
    """Render a single segment of the video"""
    global low_bands, high_bands, overall_energy, bg_img_original, sr
    segment_idx, start_time, end_time, temp_output, low_bands_data, high_bands_data, overall_energy_data, bg_img_path, sr_data = args
    
    # Set the global variables for this process
    low_bands = low_bands_data
    high_bands = high_bands_data
    overall_energy = overall_energy_data
    bg_img_original = Image.open(bg_img_path)
    sr = sr_data

    
    print(f"Rendering segment {segment_idx + 1}/{NUM_SEGMENTS} ({start_time:.1f}s - {end_time:.1f}s)...")
    
    # Create video clip for this segment
    segment_duration = end_time - start_time
    
    # Create a wrapper function that offsets time
    def make_segment_frame(t):
        return make_frame(t + start_time)
    
    segment_video = VideoClip(make_segment_frame, duration=segment_duration)
    
    # Load and trim audio for this segment
    segment_audio = AudioFileClip(audio_path).subclipped(start_time, end_time)
    
    # Load and trim overlay for this segment
    segment_overlay = VideoFileClip(overlay_path)
    
    # Handle overlay looping for this segment
    crossfade_duration = 2.0
    if segment_overlay.duration < segment_duration:
        overlay_duration = segment_overlay.duration
        num_loops = int(np.ceil(segment_duration / (overlay_duration - crossfade_duration))) + 1
        
        clips = []
        for i in range(num_loops):
            if i == 0:
                clips.append(segment_overlay.copy())
            else:
                clip = segment_overlay.copy()
                
                def make_fade_in(clip, duration):
                    def apply_fade(get_frame, t):
                        frame = get_frame(t)
                        if t < duration:
                            alpha = t / duration
                            return (frame * alpha).astype('uint8')
                        return frame
                    return VideoClip(lambda t: apply_fade(clip.get_frame, t), duration=clip.duration)
                
                clip = make_fade_in(clip, crossfade_duration)
                clips.append(clip)
        
        segment_overlay = concatenate_videoclips(clips, method="compose", padding=-crossfade_duration)
        
        if segment_overlay.duration > segment_duration:
            segment_overlay = segment_overlay.subclipped(0, segment_duration)
    else:
        # For segments, we need to offset the overlay too
        overlay_start = start_time % segment_overlay.duration
        segment_overlay = segment_overlay.subclipped(overlay_start, min(overlay_start + segment_duration, segment_overlay.duration))
    
    # Blend overlay with base video
    def blend_with_overlay_in_front(get_frame_base, get_frame_overlay):
        def make_composite_frame(t):
            base = get_frame_base(t)
            over = get_frame_overlay(t)
            
            base_img = Image.fromarray(base.astype('uint8'))
            over_img = Image.fromarray(over.astype('uint8'))
            
            result = ImageChops.screen(base_img, over_img)
            return np.array(result)
        return make_composite_frame
    
    final_segment = VideoClip(
        blend_with_overlay_in_front(segment_video.get_frame, segment_overlay.get_frame),
        duration=segment_duration
    )
    final_segment = final_segment.with_audio(segment_audio)
    
    # Render this segment
    final_segment.write_videofile(
        temp_output,
        fps=fps,
        codec='libx264',
        audio_codec='aac',
        preset='slow',
        bitrate=bitrate,
        threads=2  # Use some threading for encoding
    )
    
    print(f"Segment {segment_idx + 1} complete!")
    return temp_output


if __name__ == '__main__':
    print("Loading audio...")
    y, sr = librosa.load(audio_path)

    # Compute spectrogram for visualization
    print("Computing spectrogram...")
    n_fft = 2048
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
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

    # Calculate overall energy for background zoom
    overall_energy = magnitude.mean(axis=0)
    overall_energy = overall_energy / overall_energy.max()

    # Load background image (larger for zoom effect)
    print("Loading background image...")
    bg_img_original = Image.open(bg_image_path)

    # Calculate duration
    if duration == -1:
        duration = librosa.get_duration(y=y, sr=sr)

    print(f"\nTotal duration: {duration:.1f}s")
    print(f"Splitting into {NUM_SEGMENTS} segments for parallel rendering...\n")

    # Create segment parameters
    segment_duration = duration / NUM_SEGMENTS
    segments = []
    temp_dir = "temp_segments"
    os.makedirs(temp_dir, exist_ok=True)

    for i in range(NUM_SEGMENTS):
        start = i * segment_duration
        end = min((i + 1) * segment_duration, duration)
        temp_output = f"{temp_dir}/segment_{i:03d}.mp4"
        segments.append((i, start, end, temp_output, low_bands, high_bands, overall_energy, bg_image_path, sr))

    # Render segments in parallel
    print("Starting parallel rendering...")
    with Pool(processes=NUM_SEGMENTS) as pool:
        segment_files = pool.map(render_segment, segments)

    # Write final output
    print(f"Writing final video to {output_path}...")
    # use ffmpeg to join the segments
    os.system(f"ffmpeg -f concat -safe 0 -i <(for f in temp_segments/segment_*.mp4; do echo \"file '$PWD/$f'\"; done) -c copy {output_path}")

    # Cleanup temp files
    print("\nCleaning up temporary files...")
    for f in segment_files:
        if os.path.exists(f):
            os.remove(f)
    os.rmdir(temp_dir)

    print("Done!")