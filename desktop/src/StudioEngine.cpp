#include "StudioEngine.h"
#include "BinaryData.h"
#define TSF_IMPLEMENTATION
#include "../vendor/tinysoundfont/tsf.h"
namespace studio {
void SoundFontDeleter::operator()(tsf* value) const noexcept { if(value) tsf_close(value); }
void StudioEngine::loadSoundFont(const juce::File& file) {
    if (playing.load()) throw std::runtime_error("请先停止播放，再更换音源");
    if (!file.existsAsFile() || file.getSize() > 128*1024*1024) throw std::runtime_error("请选择不超过128MB的SF2音源");
    SoundFont next(tsf_load_filename(file.getFullPathName().toRawUTF8()));
    if (!next) throw std::runtime_error("SF2音源无法读取；原音源保留");
    for (int program : {0,4,24,32,48,73,81,89})
        if(tsf_get_presetindex(next.get(),0,program)<0) throw std::runtime_error("请使用包含钢琴、吉他、弦乐等GM预置的完整SF2；原音源保留");
    if(tsf_get_presetindex(next.get(),128,0)<0) throw std::runtime_error("SF2缺少GM鼓组；原音源保留");
    soundFont=std::move(next);
}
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
    const auto bundled=juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory().getSiblingFile("Resources").getChildFile("GeneralUser-GS.sf2");
    if(bundled.existsAsFile()) loadSoundFont(bundled);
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
        if(soundFontEnabled && soundFont) {
            voice.font.reset(tsf_copy(soundFont.get()));
            if(!voice.font || !tsf_set_max_voices(voice.font.get(),128)) throw std::runtime_error("音源声部内存分配失败");
            const std::map<std::string,int> programs={{"piano",0},{"epiano",4},{"guitar",24},{"bass",32},{"strings",48},{"flute",73},{"synth",81},{"pad",89},{"drums",0}};
            if(!tsf_channel_set_presetnumber(voice.font.get(),0,programs.at(track.instrument),track.instrument=="drums")) throw std::runtime_error("音源预置缺失");
        }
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
    fontScratch.resize(static_cast<size_t>(std::max(1,blockSize))*2);
    room.setSampleRate(rate); room.reset();
    juce::Reverb::Parameters roomParameters; roomParameters.roomSize=.38f; roomParameters.damping=.55f;
    roomParameters.wetLevel=.12f; roomParameters.dryLevel=.88f; roomParameters.width=.8f; room.setParameters(roomParameters);
    events = compile(score, rate); cursor.reset(events);
    for (auto& track : tracks) {
        track.synth->setCurrentPlaybackSampleRate(rate);
        if(track.font) tsf_set_output(track.font.get(),TSF_STEREO_INTERLEAVED,static_cast<int>(rate),-3);
    }
    finalSample = std::llround((score.endBeat() * 60 / score.tempo + 1.1) * rate);
    position.store(0); playing.store(true);
}
void StudioEngine::releaseResources() {
    playing.store(false);
    for (auto& track : tracks) { track.synth->allNotesOff(0, false); if(track.font) tsf_channel_sounds_off_all(track.font.get(),0); }
    room.reset();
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
        if(track.font) {
            int at=0;
            auto render=[&](int end) {
                const int count=end-at;
                if(count<=0) return;
                tsf_render_float(track.font.get(),fontScratch.data(),count,0);
                for(int n=0;n<count;++n) { scratch.setSample(0,at+n,fontScratch[static_cast<size_t>(n)*2]); scratch.setSample(1,at+n,fontScratch[static_cast<size_t>(n)*2+1]); }
                at=end;
            };
            for(const auto metadata:track.midi) {
                render(metadata.samplePosition);
                const auto message=metadata.getMessage();
                if(message.isNoteOn()) tsf_channel_note_on(track.font.get(),0,message.getNoteNumber(),message.getFloatVelocity());
                else if(message.isNoteOff()) tsf_channel_note_off(track.font.get(),0,message.getNoteNumber());
            }
            render(block.numSamples);
        } else track.synth->renderNextBlock(scratch, track.midi, 0, block.numSamples);
        block.buffer->addFrom(0, block.startSample, scratch, 0, 0, block.numSamples, track.left);
        if (block.buffer->getNumChannels() > 1)
            block.buffer->addFrom(1, block.startSample, scratch, 1, 0, block.numSamples, track.right);
    }
    if(roomEnabled && block.buffer->getNumChannels()>1)
        room.processStereo(block.buffer->getWritePointer(0,block.startSample),block.buffer->getWritePointer(1,block.startSample),block.numSamples);
    // A final safety ceiling; not a mastered mix or a substitute for track gain staging.
    for (int c = 0; c < block.buffer->getNumChannels(); ++c) {
        auto* output = block.buffer->getWritePointer(c, block.startSample);
        for (int i = 0; i < block.numSamples; ++i) output[i] = juce::jlimit(-0.98f, 0.98f, output[i]);
    }
    position.store(cursor.samplePosition() / rate * score.tempo / 60, std::memory_order_relaxed);
    if (cursor.samplePosition() >= finalSample) playing.store(false);
}
}
