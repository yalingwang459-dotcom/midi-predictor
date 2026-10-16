#include "StudioEngine.h"
#include "BinaryData.h"
namespace studio {
StudioEngine::StudioEngine() {
    juce::AudioFormatManager formats; formats.registerBasicFormats();
    for (const auto* id : {"piano", "epiano", "strings", "bass", "guitar", "flute", "synth", "pad"}) {
        int size = 0;
        const auto resource = juce::String(id) + "_json";
        const auto* data = BinaryData::getNamedResource(resource.toRawUTF8(), size);
        juce::var json;
        if (!data || juce::JSON::parse(juce::String::fromUTF8(data, size), json).failed() || !json.isObject())
            throw std::runtime_error("内置音源文件无效");
        const auto& properties = json.getDynamicObject()->getProperties();
        for (int i = 0; i < properties.size(); ++i) {
            const int root = properties.getName(i).toString().getIntValue();
            juce::MemoryBlock bytes;
            juce::MemoryOutputStream decoded(bytes, false);
            if (!juce::Base64::convertFromBase64(decoded, properties.getValueAt(i).toString().fromFirstOccurrenceOf(",", false, false)))
                throw std::runtime_error("音源采样编码无效");
            std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(std::make_unique<juce::MemoryInputStream>(bytes, true)));
            if (!reader) throw std::runtime_error("音源无法解码");
            juce::BigInteger range;
            const int first = i == 0 ? 0 : root - 1;
            const int last = i == properties.size() - 1 ? 127 : root + 1;
            range.setRange(first, last - first + 1, true);
            banks[id].push_back(new juce::SamplerSound(id, *reader, range, root, 0.002, juce::String(id) == "piano" ? 0.5 : 0.12, 30));
        }
    }
    // Deliberate synthetic drum samples, built off the audio thread. Not music generation.
    for (int pitch : {36, 38, 42, 46, 49, 51}) {
        juce::WavAudioFormat wav;
        const int frames = pitch == 36 ? 16000 : 10000;
        juce::AudioBuffer<float> wave(1, frames);
        juce::Random noise(pitch);
        double phase = 0;
        for (int i = 0; i < frames; ++i) {
            const double t = i / 48000.0;
            phase += juce::MathConstants<double>::twoPi * (45 + 110 * std::exp(-35*t)) / 48000.0;
            wave.setSample(0, i, static_cast<float>((pitch == 36 ? std::sin(phase) : noise.nextFloat()*2-1) * std::exp(-t * (pitch == 36 ? 15 : 35)) * 0.5));
        }
        auto stream = std::make_unique<juce::MemoryOutputStream>();
        auto* raw = stream.get();
        std::unique_ptr<juce::AudioFormatWriter> writer(wav.createWriterFor(stream.release(), 48000, 1, 16, {}, 0));
        if (!writer || !writer->writeFromAudioSampleBuffer(wave, 0, frames)) throw std::runtime_error("鼓采样初始化失败");
        // The writer owns its stream; copy the completed audio before destruction.
        writer->flush();
        const auto bytes = raw->getMemoryBlock();
        writer.reset();
        std::unique_ptr<juce::AudioFormatReader> reader(wav.createReaderFor(new juce::MemoryInputStream(bytes, true), true));
        if (!reader) throw std::runtime_error("鼓采样解码失败");
        juce::BigInteger range; range.setBit(pitch);
        banks["drums"].push_back(new juce::SamplerSound("drum", *reader, range, pitch, 0.001, 0.04, 1));
    }
}
void StudioEngine::load(const Score& next) {
    validate(next); playing.store(false); score = next; tracks.clear();
    for (const auto& track : score.tracks) {
        VoiceTrack voice;
        voice.synth = std::make_unique<juce::Synthesiser>();
        for (int i = 0; i < 32; ++i) voice.synth->addVoice(new juce::SamplerVoice());
        for (const auto& sound : banks.at(track.instrument)) voice.synth->addSound(sound);
        const float angle = static_cast<float>((track.pan + 1) * juce::MathConstants<double>::pi / 4);
        voice.left = static_cast<float>(track.volume) * std::cos(angle) * 0.5f;
        voice.right = static_cast<float>(track.volume) * std::sin(angle) * 0.5f;
        voice.midi.ensureSize(static_cast<size_t>(track.notes.size() * 32 + 128));
        tracks.push_back(std::move(voice));
    }
}
void StudioEngine::prepareToPlay(int blockSize, double sampleRate) {
    rate = sampleRate;
    scratch.setSize(2, std::max(1, blockSize));
    events = compile(score, rate); cursor.reset(events);
    for (auto& track : tracks) track.synth->setCurrentPlaybackSampleRate(rate);
    finalSample = std::llround((score.endBeat() * 60 / score.tempo + 1.1) * rate);
    position.store(0); playing.store(true);
}
void StudioEngine::releaseResources() {
    playing.store(false);
    for (auto& track : tracks) track.synth->allNotesOff(0, false);
}
void StudioEngine::getNextAudioBlock(const juce::AudioSourceChannelInfo& block) {
    block.clearActiveBufferRegion();
    if (!playing.load() || block.numSamples > scratch.getNumSamples()) return;
    for (auto& track : tracks) track.midi.clear();
    cursor.block(block.numSamples, [&](const Event& e, int offset) {
        tracks[static_cast<size_t>(e.track)].midi.addEvent(e.on
            ? juce::MidiMessage::noteOn(1, e.pitch, static_cast<juce::uint8>(e.velocity))
            : juce::MidiMessage::noteOff(1, e.pitch), offset);
    });
    for (auto& track : tracks) {
        scratch.clear();
        track.synth->renderNextBlock(scratch, track.midi, 0, block.numSamples);
        block.buffer->addFrom(0, block.startSample, scratch, 0, 0, block.numSamples, track.left);
        if (block.buffer->getNumChannels() > 1)
            block.buffer->addFrom(1, block.startSample, scratch, 1, 0, block.numSamples, track.right);
    }
    // A final safety ceiling; not a mastered mix or a substitute for track gain staging.
    for (int c = 0; c < block.buffer->getNumChannels(); ++c) {
        auto* output = block.buffer->getWritePointer(c, block.startSample);
        for (int i = 0; i < block.numSamples; ++i) output[i] = juce::jlimit(-0.98f, 0.98f, output[i]);
    }
    position.store(cursor.samplePosition() / rate * score.tempo / 60, std::memory_order_relaxed);
    if (cursor.samplePosition() >= finalSample) playing.store(false);
}
}
