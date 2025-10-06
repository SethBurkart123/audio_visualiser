import librosa
import numpy as np
from moviepy import VideoClip, AudioFileClip, VideoFileClip
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

# Load audio
audio_path = "songs/Cybernetic_Pulse.mp3"
bg_image_path = "backgrounds/thick-clouds-in-a-futuristic-city-ketlpajwjhs7ky2h.jpg"
output_path = "videos/cybernetic_pulse_visualizer.mp4"
overlay_path = "resources/overlay.mp4"

print("Loading audio...")
y, sr = librosa.load(audio_path)
duration = 15  # Only first 15 seconds for preview

# Compute spectrogram for visualization
print("Computing spectrogram...")
hop_length = 512
n_fft = 2048
D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
magnitude = np.abs(D)

# Create two frequency bands for dual overlay
n_bands_low = 128  # More bands for smoother curve
n_bands_high = 128

# Low frequencies (bass/mids)
low_freq_size = magnitude.shape[0] // 4
low_bands = np.array([magnitude[i*low_freq_size//n_bands_low:(i+1)*low_freq_size//n_bands_low].mean(axis=0) 
                      for i in range(n_bands_low)])

# High frequencies (treble)
high_freq_start = magnitude.shape[0] // 4
high_bands = np.array([magnitude[high_freq_start + i*(magnitude.shape[0]-high_freq_start)//n_bands_high:
                                 high_freq_start + (i+1)*(magnitude.shape[0]-high_freq_start)//n_bands_high].mean(axis=0) 
                       for i in range(n_bands_high)])

# Normalize
low_bands = low_bands / low_bands.max() * 100
high_bands = high_bands / high_bands.max() * 100

# Calculate overall energy for background zoom
overall_energy = magnitude.mean(axis=0)
overall_energy = overall_energy / overall_energy.max()

# Video parameters
width, height = 1280, 720
fps = 30

# Load background image (larger for zoom effect)
print("Loading background image...")
bg_img_original = Image.open(bg_image_path)

def make_frame(t):
    # Calculate which audio frame we're at
    audio_frame = int(t * sr / hop_length)
    if audio_frame >= low_bands.shape[1]:
        audio_frame = low_bands.shape[1] - 1
    
    # Calculate zoom based on audio energy (1.0 to 1.15x zoom)
    energy = overall_energy[audio_frame]
    zoom_factor = 1.0 + (energy * 0.15)  # Max 15% zoom
    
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
    
    # Create a drawing layer for the waveforms
    wave_layer = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(wave_layer)
    
    # Draw smooth curves from bottom left to bottom right
    curve_height_scale = 2.5
    base_y = height
    
    # First curve (low frequencies) - more opaque white
    points_low = []
    for i in range(n_bands_low):
        x = int(i * width / n_bands_low)
        y = base_y - int(current_low[i] * curve_height_scale)
        points_low.append((x, y))
    
    # Add corners to complete the polygon
    points_low.append((width, base_y))
    points_low.append((0, base_y))
    
    # Draw filled polygon for low frequencies
    draw.polygon(points_low, fill=(255, 255, 255, 70))
    
    # Second curve (high frequencies) - more opaque white
    points_high = []
    for i in range(n_bands_high):
        x = int(i * width / n_bands_high)
        y = base_y - int(current_high[i] * curve_height_scale * 1.3)
        points_high.append((x, y))
    
    # Add corners to complete the polygon
    points_high.append((width, base_y))
    points_high.append((0, base_y))
    
    # Draw filled polygon for high frequencies
    draw.polygon(points_high, fill=(255, 255, 255, 45))
    
    # Composite the wave layer onto the frame
    frame = Image.alpha_composite(frame, wave_layer)
    
    # Convert to RGB for text drawing
    frame = frame.convert('RGB')
    draw = ImageDraw.Draw(frame)
    
    # Add title text (NO shadows, centered vertically)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 90)
        subtitle_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
    
    # Title - white, centered
    title = "CYBERNETIC PULSE"
    bbox = draw.textbbox((0, 0), title, font=title_font)
    title_width = bbox[2] - bbox[0]
    title_height = bbox[3] - bbox[1]
    
    # Subtitle dimensions for spacing calculation
    subtitle = "No Copyright Music"
    subtitle_bbox = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    subtitle_width = subtitle_bbox[2] - subtitle_bbox[0]
    subtitle_height = subtitle_bbox[3] - subtitle_bbox[1]
    
    # Calculate vertical centering
    gap = 20  # Gap between title and subtitle
    total_text_height = title_height + gap + subtitle_height
    start_y = (height - total_text_height) // 2
    
    title_x = (width - title_width) // 2
    title_y = start_y
    
    # Calculate subtitle position
    subtitle_x = (width - subtitle_width) // 2
    subtitle_y = title_y + title_height + gap
    
    # Draw white box behind subtitle
    # Box starts from subtitle position with a gap, extends to end of title
    box_gap = 15  # Gap from subtitle text
    box_x1 = subtitle_x - box_gap
    box_y1 = subtitle_y - box_gap
    box_x2 = title_x + title_width + box_gap  # Extend to end of title
    box_y2 = subtitle_y + subtitle_height + box_gap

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

print("Creating base video (15 second preview)...")
base_video = VideoClip(make_frame, duration=duration)

# Load audio (only first 15 seconds)
audio = AudioFileClip(audio_path).subclipped(0, duration)

# Load overlay video and loop it if needed
print("Loading overlay...")
overlay_video = VideoFileClip(overlay_path)
# Loop the overlay to match duration if it's shorter
if overlay_video.duration < duration:
    overlay_video = overlay_video.loop(duration=duration)
else:
    overlay_video = overlay_video.subclipped(0, duration)

# Composite: overlay in front, then base video behind with screen blend
def blend_with_overlay_in_front(get_frame_base, get_frame_overlay):
    def make_composite_frame(t):
        base = get_frame_base(t)
        over = get_frame_overlay(t)

        # Convert to PIL for blending
        base_img = Image.fromarray(base.astype('uint8'))
        over_img = Image.fromarray(over.astype('uint8'))

        # Screen blend: overlay in front
        result = ImageChops.screen(base_img, over_img)

        return np.array(result)
    return make_composite_frame

final_video = VideoClip(blend_with_overlay_in_front(base_video.get_frame, overlay_video.get_frame), duration=duration)
final_video = final_video.with_audio(audio)

# Write video
print(f"Rendering video to {output_path}...")
final_video.write_videofile(output_path, fps=fps, codec='libx264', audio_codec='aac', 
                            preset='medium', bitrate='2000k')

print("Done!")