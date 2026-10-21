#include "ProjectIO.h"
namespace studio {
namespace {
juce::var object() { return juce::var(new juce::DynamicObject()); }
void put(juce::var& value, const char* key, const juce::var& item) { value.getDynamicObject()->setProperty(key, item); }
juce::var field(const juce::var& value, const char* key) {
    if (!value.isObject() || !value.hasProperty(key)) throw std::runtime_error(std::string("缺少字段：") + key);
    return value[key];
}
double number(const juce::var& value, const char* key) {
    const auto v = field(value, key);
    if (!v.isInt() && !v.isInt64() && !v.isDouble()) throw std::runtime_error("数字字段类型错误");
    return static_cast<double>(v);
}
int integer(const juce::var& value, const char* key) {
    const auto n = number(value, key);
    if (!std::isfinite(n) || n != std::floor(n) || n < -1000000 || n > 1000000) throw std::runtime_error("整数字段无效");
    return static_cast<int>(n);
}
std::string text(const juce::var& value, const char* key) {
    const auto v = field(value, key);
    if (!v.isString() || v.toString().length() > 200) throw std::runtime_error("文字字段无效");
    return v.toString().toStdString();
}
bool boolean(const juce::var& value, const char* key) {
    const auto v = field(value, key);
    if (!v.isBool()) throw std::runtime_error("开关字段无效");
    return static_cast<bool>(v);
}
void atomicWrite(const juce::File& file, const juce::MemoryBlock& bytes) {
    juce::TemporaryFile temporary(file);
    if (!temporary.getFile().replaceWithData(bytes.getData(), bytes.getSize()) || !temporary.overwriteTargetFileWithTemporary())
        throw std::runtime_error("工程写入失败，原文件已保留");
}
}
Score readProject(const juce::File& file) {
    if (file.getSize() > 10 * 1024 * 1024) throw std::runtime_error("工程文件超过10MB");
    juce::var value;
    if (juce::JSON::parse(file.loadFileAsString(), value).failed() || integer(value, "version") != 1)
        throw std::runtime_error("工程JSON格式或版本无效");
    Score score;
    score.title = text(value, "title"); score.chords = text(value, "chords");
    score.tempo = number(value, "tempo"); score.numerator = integer(value, "numerator");
    score.denominator = integer(value, "denominator"); score.bars = integer(value, "bars");
    score.tonic = integer(value, "tonic"); score.minor = boolean(value, "minor");
    if(value.hasProperty("harmony_start_bar")) score.harmonyStartBar=integer(value,"harmony_start_bar");
    if(value.hasProperty("harmony_bars")) score.harmonyBars=integer(value,"harmony_bars");
    if(value.hasProperty("harmony_guidance")) score.harmonyGuidance=boolean(value,"harmony_guidance");
    const auto tracks = field(value, "tracks");
    if (!tracks.isArray() || tracks.size() > 16) throw std::runtime_error("轨道列表无效");
    int total = 0;
    for (const auto& t : *tracks.getArray()) {
        Track track;
        track.id = text(t, "id"); track.name = text(t, "name"); track.instrument = text(t, "instrument"); track.role = text(t, "role");
        track.volume = number(t, "volume"); track.pan = number(t, "pan"); track.mute = boolean(t, "mute"); track.solo = boolean(t, "solo");
        const auto notes = field(t, "notes");
        if (!notes.isArray() || (total += notes.size()) > 10000) throw std::runtime_error("音符列表无效");
        for (const auto& n : *notes.getArray())
            track.notes.push_back({integer(n, "pitch"), number(n, "start_beat"), number(n, "duration_beats"), integer(n, "velocity")});
        score.tracks.push_back(std::move(track));
    }
    validate(score); return score;
}
juce::var projectJson(const Score& score) {
    validate(score);
    auto value = object();
    put(value, "version", 1); put(value, "title", juce::String(score.title)); put(value, "chords", juce::String(score.chords));
    put(value, "tempo", score.tempo); put(value, "numerator", score.numerator); put(value, "denominator", score.denominator);
    put(value, "bars", score.bars); put(value, "tonic", score.tonic); put(value, "minor", score.minor);
    put(value,"harmony_start_bar",score.harmonyStartBar);put(value,"harmony_bars",score.harmonyBars);put(value,"harmony_guidance",score.harmonyGuidance);
    juce::Array<juce::var> tracks;
    for (const auto& t : score.tracks) {
        auto track = object();
        put(track, "id", juce::String(t.id)); put(track, "name", juce::String(t.name)); put(track, "instrument", juce::String(t.instrument));
        put(track, "role", juce::String(t.role)); put(track, "volume", t.volume); put(track, "pan", t.pan); put(track, "mute", t.mute); put(track, "solo", t.solo);
        juce::Array<juce::var> notes;
        for (const auto& n : t.notes) {
            auto note = object(); put(note, "pitch", n.pitch); put(note, "start_beat", n.start);
            put(note, "duration_beats", n.duration); put(note, "velocity", n.velocity); notes.add(note);
        }
        put(track, "notes", notes); tracks.add(track);
    }
    put(value, "tracks", tracks);
    return value;
}
void writeProject(const juce::File& file, const Score& score) {
    const auto json = juce::JSON::toString(projectJson(score));
    atomicWrite(file, juce::MemoryBlock(json.toRawUTF8(), json.getNumBytesAsUTF8()));
}
Score readMidi(const juce::File& file) {
    if (file.getSize() > 10 * 1024 * 1024) throw std::runtime_error("MIDI超过10MB");
    auto input = file.createInputStream(); juce::MidiFile midi;
    if (!input || !midi.readFrom(*input) || midi.getTimeFormat() <= 0) throw std::runtime_error("需使用PPQ格式MIDI");
    Score score; score.title = file.getFileNameWithoutExtension().toStdString();
    const double ppq = midi.getTimeFormat();
    for (int i = 0; i < midi.getNumTracks(); ++i) {
        juce::MidiMessageSequence seq(*midi.getTrack(i)); seq.updateMatchedPairs();
        for (int j = 0; j < seq.getNumEvents(); ++j) {
            const auto& m = seq.getEventPointer(j)->message;
            if (m.isTempoMetaEvent()) {
                if (m.getTimeStamp() > 0) throw std::runtime_error("暂不支持中途变速MIDI，请先在DAW中转换为固定速度");
                score.tempo = 60.0 / m.getTempoSecondsPerQuarterNote();
            }
            if (m.isTimeSignatureMetaEvent()) {
                if (m.getTimeStamp() > 0) throw std::runtime_error("暂不支持中途变拍MIDI");
                m.getTimeSignatureInfo(score.numerator, score.denominator);
            }
        }
        for (int channel = 1; channel <= 16; ++channel) {
            Track track; track.id = juce::Uuid().toString().toStdString();
            track.name = "MIDI " + std::to_string(i + 1) + "/" + std::to_string(channel);
            if (channel == 10) { track.instrument = "drums"; track.role = "drums"; }
            const std::vector<std::string> bankNames {"piano","epiano","strings","bass","guitar","flute","synth","pad"};
            const int bankPrograms[] {0,4,48,32,24,73,81,89};
            for (int j = 0; j < seq.getNumEvents(); ++j) {
                const auto* event = seq.getEventPointer(j); const auto& m = event->message;
                if (m.getChannel() == channel && m.isProgramChange() && channel != 10) {
                    if (m.getTimeStamp() > 0) throw std::runtime_error("暂不支持轨道中途更换音色");
                    for (size_t k=0; k<bankNames.size(); ++k) if (m.getProgramChangeNumber()==bankPrograms[k]) track.instrument=bankNames[k];
                    if (track.instrument=="bass") track.role="bass";
                }
                if (m.getChannel()==channel && m.isController()) {
                    if (m.getTimeStamp()>0 && (m.getControllerNumber()==7 || m.getControllerNumber()==10)) throw std::runtime_error("暂不支持MIDI混音自动化");
                    if (m.getControllerNumber()==7) track.volume=m.getControllerValue()/127.0;
                    if (m.getControllerNumber()==10) track.pan=juce::jlimit(-1.0,1.0,(m.getControllerValue()-64)/63.0);
                }
                if (m.getChannel() != channel || !m.isNoteOn() || event->noteOffObject == nullptr) continue;
                const double start = m.getTimeStamp() / ppq, end = event->noteOffObject->message.getTimeStamp() / ppq;
                if (end > start) track.notes.push_back({m.getNoteNumber(), start, end-start, m.getVelocity()});
            }
            if (!track.notes.empty()) score.tracks.push_back(std::move(track));
        }
    }
    if (score.tracks.empty()) throw std::runtime_error("MIDI中没有完整音符");
    if (score.numerator < 1 || score.numerator > 16 ||
        (score.denominator != 2 && score.denominator != 4 && score.denominator != 8 && score.denominator != 16))
        throw std::runtime_error("MIDI拍号超出支持范围");
    double lastBeat = 0;
    for (const auto& track : score.tracks) for (const auto& note : track.notes)
        lastBeat = std::max(lastBeat, note.start + note.duration);
    if (!std::isfinite(lastBeat) || lastBeat > 64 * score.barBeats()) throw std::runtime_error("MIDI超出64小节");
    score.bars = std::max(1, static_cast<int>(std::ceil(lastBeat / score.barBeats())));
    validate(score); return score;
}
void writeMidi(const juce::File& file, const Score& score) {
    validate(score); juce::MidiFile midi; midi.setTicksPerQuarterNote(960);
    juce::MidiMessageSequence meta;
    meta.addEvent(juce::MidiMessage::tempoMetaEvent(static_cast<int>(60000000 / score.tempo)));
    meta.addEvent(juce::MidiMessage::timeSignatureMetaEvent(score.numerator, score.denominator)); midi.addTrack(meta);
    int nextChannel = 1;
    const std::vector<std::string> names {"piano","epiano","strings","bass","guitar","flute","synth","pad"};
    const int programs[] {0,4,48,32,24,73,81,89};
    for (const auto& t : score.tracks) {
        if (nextChannel == 10) ++nextChannel;
        const int channel = t.instrument == "drums" ? 10 : nextChannel++;
        if (channel > 16) throw std::runtime_error("最多15条非鼓MIDI轨道");
        juce::MidiMessageSequence seq;
        seq.addEvent(juce::MidiMessage::textMetaEvent(3, juce::String(t.name)));
        seq.addEvent(juce::MidiMessage::controllerEvent(channel,7,static_cast<int>(std::round(t.volume*127))));
        seq.addEvent(juce::MidiMessage::controllerEvent(channel,10,static_cast<int>(std::round(t.pan*63+64))));
        const auto found = std::find(names.begin(), names.end(), t.instrument);
        if (found != names.end()) seq.addEvent(juce::MidiMessage::programChange(channel, programs[std::distance(names.begin(), found)]));
        for (const auto& n : t.notes) {
            auto on = juce::MidiMessage::noteOn(channel, n.pitch, static_cast<juce::uint8>(n.velocity)); on.setTimeStamp(n.start * 960);
            auto off = juce::MidiMessage::noteOff(channel, n.pitch); off.setTimeStamp((n.start+n.duration) * 960);
            seq.addEvent(on); seq.addEvent(off);
        }
        seq.sort(); midi.addTrack(seq);
    }
    juce::MemoryOutputStream output;
    if (!midi.writeTo(output)) throw std::runtime_error("MIDI编码失败");
    atomicWrite(file, output.getMemoryBlock());
}
}
