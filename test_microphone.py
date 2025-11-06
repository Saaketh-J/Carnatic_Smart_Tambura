"""
Microphone Test Script
Tests your audio setup to diagnose issues
"""

import sounddevice as sd
import numpy as np

def test_audio_devices():
    """List all audio devices"""
    print("\n" + "="*70)
    print("AUDIO DEVICES")
    print("="*70)

    devices = sd.query_devices()
    print(f"\nTotal devices: {len(devices)}")
    print(f"Default input device: {sd.default.device[0]}")
    print(f"Default output device: {sd.default.device[1]}")

    print("\n" + "-"*70)
    print("INPUT DEVICES (Microphones):")
    print("-"*70)

    input_devices = [(i, d) for i, d in enumerate(devices) if d['max_input_channels'] > 0]
    if input_devices:
        for i, device in input_devices:
            marker = " ← DEFAULT" if i == sd.default.device[0] else ""
            print(f"  [{i}] {device['name']}{marker}")
            print(f"      Sample rate: {device['default_samplerate']} Hz")
            print(f"      Channels: {device['max_input_channels']}")
            print()
    else:
        print("  ❌ No input devices found!")

    print("-"*70)
    print("OUTPUT DEVICES (Speakers):")
    print("-"*70)

    output_devices = [(i, d) for i, d in enumerate(devices) if d['max_output_channels'] > 0]
    if output_devices:
        for i, device in output_devices:
            marker = " ← DEFAULT" if i == sd.default.device[1] else ""
            print(f"  [{i}] {device['name']}{marker}")
            print(f"      Sample rate: {device['default_samplerate']} Hz")
            print(f"      Channels: {device['max_output_channels']}")
            print()
    else:
        print("  ❌ No output devices found!")

def test_microphone_input():
    """Test microphone input"""
    print("\n" + "="*70)
    print("MICROPHONE INPUT TEST")
    print("="*70)

    try:
        print("\nRecording 3 seconds of audio...")
        print("(Speak into your microphone)")

        duration = 3
        sample_rate = 22050

        # Record audio
        recording = sd.rec(int(duration * sample_rate), 
                          samplerate=sample_rate, 
                          channels=1,
                          dtype='float32')

        # Show progress
        for i in range(duration):
            sd.sleep(1000)
            print(f"  {i+1}/{duration} seconds...")

        # Analyze recording
        audio_data = recording.flatten()
        max_level = np.max(np.abs(audio_data))
        mean_level = np.mean(np.abs(audio_data))
        rms_level = np.sqrt(np.mean(audio_data**2))

        print(f"\n✅ Recording complete!")
        print(f"\nAudio statistics:")
        print(f"  Max level:  {max_level:.6f}")
        print(f"  Mean level: {mean_level:.6f}")
        print(f"  RMS level:  {rms_level:.6f}")

        if max_level > 0.1:
            print(f"\n✅ EXCELLENT: Microphone is working well!")
        elif max_level > 0.01:
            print(f"\n⚠️  WARNING: Microphone is quiet. Check volume!")
        elif max_level > 0.001:
            print(f"\n⚠️  WARNING: Microphone is very quiet!")
        else:
            print(f"\n❌ ERROR: No audio detected! Microphone may not be working!")

        return max_level > 0.001

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False

def test_speaker_output():
    """Test speaker output"""
    print("\n" + "="*70)
    print("SPEAKER OUTPUT TEST")
    print("="*70)

    try:
        print("\nPlaying 2-second tone...")
        print("(You should hear a beep)")

        # Generate tone
        duration = 2
        sample_rate = 44100
        frequency = 440  # A note
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        tone = np.sin(2 * np.pi * frequency * t) * 0.3

        # Play tone
        sd.play(tone, sample_rate, blocking=False)
        sd.wait()

        print("\n✅ Playback complete!")
        print("   Did you hear the tone? (yes/no)")

        return True

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False

def test_streaming():
    """Test real-time audio streaming"""
    print("\n" + "="*70)
    print("REAL-TIME STREAMING TEST")
    print("="*70)

    try:
        print("\nTesting real-time audio stream (5 seconds)...")
        print("(Speak into your microphone)")

        audio_data = []

        def callback(indata, frames, time_info, status):
            if status:
                print(f"Status: {status}")
            audio_data.append(indata.copy())

        # Open stream
        stream = sd.InputStream(
            channels=1,
            samplerate=22050,
            callback=callback,
            blocksize=2048,
            latency='low'
        )

        with stream:
            for i in range(5):
                sd.sleep(1000)
                print(f"  {i+1}/5 seconds... ({len(audio_data)} chunks)")

        # Analyze
        if audio_data:
            all_audio = np.concatenate(audio_data).flatten()
            max_level = np.max(np.abs(all_audio))
            print(f"\n✅ Stream OK! Max level: {max_level:.6f}")
            return max_level > 0.001
        else:
            print(f"\n❌ No audio data received!")
            return False

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False

def main():
    print("\n" + "="*70)
    print("   CARNATIC SINGING APP - MICROPHONE TEST SUITE")
    print("="*70)

    # Run tests
    test_audio_devices()

    mic_ok = test_microphone_input()

    speaker_ok = test_speaker_output()

    stream_ok = test_streaming()

    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)

    print(f"\nMicrophone input:    {'✅ OK' if mic_ok else '❌ FAILED'}")
    print(f"Speaker output:      {'✅ OK' if speaker_ok else '❌ FAILED'}")
    print(f"Real-time stream:    {'✅ OK' if stream_ok else '❌ FAILED'}")

    if mic_ok and speaker_ok and stream_ok:
        print("\n🎉 All tests passed! Your audio setup should work.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")

    print("\n" + "="*70)

if __name__ == "__main__":
    main()
