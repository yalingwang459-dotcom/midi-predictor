#pragma once
#include "Score.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <atomic>
#include <map>
#include <memory>
struct tsf;
namespace studio {
struct SoundFontDeleter { void operator()(tsf*) const noexcept; };
using SoundFont = std::unique_ptr<tsf, SoundFontDeleter>;
// Caller detaches AudioSourcePlayer before load/prepare/release. Audio and model
// threads never share a mutable Score. Inference is deliberately not wired here.
class StudioEngine : public juce::AudioSource {
public:
    StudioEngine();
    void loadSoundFont(const juce::File& file); // detached only; atomic replacement
    bool hasSoundFont() const noexcept { return soundFont != nullptr; }
    void useSoundFont(bool enabled) { soundFontEnabled=enabled; }
    void setRoom(bool enabled) { roomEnabled=enabled; }
    void load(const Score& next);
    void prepareToPlay(int blockSize, double sampleRate) override;
    void releaseResources() override;
    void getNextAudioBlock(const juce::AudioSourceChannelInfo& block) override;
    double beat() const noexcept { return position.load(std::memory_order_relaxed); }
    bool isPlaying() const noexcept { return playing.load(); }
private:
    struct VoiceTrack {
        std::unique_ptr<juce::Synthesiser> synth;
        SoundFont font;
        juce::MidiBuffer midi;
        float left = 0, right = 0;
    };
    using Sound = juce::ReferenceCountedObjectPtr<juce::SynthesiserSound>;
    std::map<std::string, std::vector<Sound>> banks;
    std::vector<VoiceTrack> tracks;
    SoundFont soundFont;
    bool soundFontEnabled=true, roomEnabled=false;
    std::vector<float> fontScratch;
    juce::Reverb room;
    Score score;
    std::vector<Event> events;
    EventCursor cursor;
    juce::AudioBuffer<float> scratch;
    std::atomic<double> position {0};
    std::atomic<bool> playing {false};
    double rate = 48000;
    int64_t finalSample = 0;
};
}
