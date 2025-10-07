import os
import random
import shutil
from multiprocessing import Pool
from generate import generateVideo


def get_title_from_filename(filename):
    """
    Convert filename to title format.
    Example: 'cybernetic_pulse.mp3' -> 'Cybernetic Pulse'
    """
    # Remove .mp3 extension
    name = filename.replace('.mp3', '')
    # Replace underscores with spaces
    name = name.replace('_', ' ')
    # Capitalize first letter of each word
    title = name.title()
    return title


def process_single_video(args):
    """Process a single video - function for multiprocessing pool"""
    song_file, background_file, songs_dir, backgrounds_dir, outputs_dir, songs_done_dir, backgrounds_done_dir, idx, total = args
    
    print(f"\n{'='*60}")
    print(f"[{idx}/{total}] Processing: {song_file}")
    print(f"{'='*60}\n")
    
    # Build paths
    audio_path = os.path.join(songs_dir, song_file)
    bg_image_path = os.path.join(backgrounds_dir, background_file)
    
    # Generate output filename (remove .mp3, add .mp4)
    output_filename = song_file.replace('.mp3', '.mp4')
    output_path = os.path.join(outputs_dir, output_filename)
    
    # Get title from filename
    title = get_title_from_filename(song_file)
    
    print(f"Title: {title}")
    print(f"Background: {background_file}")
    print(f"Output: {output_path}\n")
    
    try:
        # Generate video
        generateVideo(
            audio_path=audio_path,
            bg_image_path=bg_image_path,
            output_path=output_path,
            title=title
        )
        
        # Move song to done folder
        song_done_path = os.path.join(songs_done_dir, song_file)
        shutil.move(audio_path, song_done_path)
        
        # Move background to done folder
        bg_done_path = os.path.join(backgrounds_done_dir, background_file)
        shutil.move(bg_image_path, bg_done_path)
        
        return True, song_file, None
        
    except Exception as e:
        error_msg = f"Error processing {song_file}: {str(e)}"
        print(f"\n✗ {error_msg}\n")
        return False, song_file, error_msg


def main():
    # Define paths
    songs_dir = "songs/todo"
    backgrounds_dir = "backgrounds/todo"
    outputs_dir = "outputs"
    songs_done_dir = "songs/done"
    backgrounds_done_dir = "backgrounds/done"
    
    # Create necessary directories if they don't exist
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(songs_done_dir, exist_ok=True)
    os.makedirs(backgrounds_done_dir, exist_ok=True)
    
    # Get all MP3 files from songs/todo
    song_files = [f for f in os.listdir(songs_dir) if f.lower().endswith('.mp3')]
    
    if not song_files:
        print("No MP3 files found in songs/todo directory!")
        return
    
    # Get all background images
    background_files = [f for f in os.listdir(backgrounds_dir) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    
    if not background_files:
        print("No background images found in backgrounds/todo directory!")
        return
    
    print(f"Found {len(song_files)} songs to process")
    print(f"Found {len(background_files)} background images available")
    print("Processing up to 8 videos in parallel\n")
    
    # Prepare arguments for each video
    tasks = []
    for idx, song_file in enumerate(song_files, 1):
        # Get random background for each song
        background_file = random.choice(background_files)
        
        task_args = (
            song_file,
            background_file,
            songs_dir,
            backgrounds_dir,
            outputs_dir,
            songs_done_dir,
            backgrounds_done_dir,
            idx,
            len(song_files)
        )
        tasks.append(task_args)
    
    # Process videos in parallel (max 8 at a time)
    num_processes = min(8, len(tasks))
    
    print(f"Starting parallel processing with {num_processes} workers...")
    print(f"{'='*60}\n")
    
    with Pool(processes=num_processes) as pool:
        results = pool.map(process_single_video, tasks)
    
    # Summary
    print(f"\n{'='*60}")
    print("PROCESSING COMPLETE - SUMMARY")
    print(f"{'='*60}\n")
    
    successful = [r for r in results if r[0]]
    failed = [r for r in results if not r[0]]
    
    print(f"✓ Successful: {len(successful)}/{len(results)}")
    if failed:
        print(f"✗ Failed: {len(failed)}/{len(results)}")
        print("\nFailed videos:")
        for _, song_file, error in failed:
            print(f"  - {song_file}: {error}")
    
    print(f"\n{'='*60}\n")


if __name__ == '__main__':
    main()