#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace studio {
struct Note { int pitch = 60; double start = 0, duration = 0.5; int velocity = 80; };
struct Track {
    std::string id, name = "旋律", instrument = "piano", role = "melody";
    double volume = 0.75, pan = 0;
    bool mute = false, solo = false;
    std::vector<Note> notes;
};
struct Score {
    std::string title = "未命名作品", chords;
    double tempo = 80;
    int numerator = 4, denominator = 4, tonic = 0, bars = 4;
    bool minor = false;
    int harmonyStartBar = 1, harmonyBars = 2;
    bool harmonyGuidance = false;
    std::vector<Track> tracks;
    double barBeats() const { return numerator * 4.0 / denominator; }
    double endBeat() const {
        double end = bars * barBeats();
        for (const auto& track : tracks) for (const auto& note : track.notes)
            end = std::max(end, note.start + note.duration);
        return end;
    }
};
inline bool instrumentSupported(const std::string& value) {
    for (auto s : {"piano", "epiano", "strings", "bass", "guitar", "flute", "synth", "pad", "drums"})
        if (value == s) return true;
    return false;
}
inline void validate(const Score& score) {
    if (!std::isfinite(score.tempo) || score.tempo < 20 || score.tempo > 300 ||
        score.numerator < 1 || score.numerator > 16 ||
        (score.denominator != 2 && score.denominator != 4 && score.denominator != 8 && score.denominator != 16) ||
        score.bars < 1 || score.bars > 64 || score.tonic < 0 || score.tonic > 11 ||
        score.tracks.empty() || score.tracks.size() > 16 || score.harmonyStartBar<1 ||
        (score.harmonyBars!=1 && score.harmonyBars!=2 && score.harmonyBars!=4) || score.harmonyStartBar-1+score.harmonyBars>64)
        throw std::runtime_error("工程速度、拍号、小节或轨道数量无效");
    size_t count = 0;
    std::vector<std::string> ids;
    for (const auto& track : score.tracks) {
        if (track.id.empty() || track.name.empty() || !instrumentSupported(track.instrument) ||
            !std::isfinite(track.volume) || track.volume < 0 || track.volume > 1 ||
            !std::isfinite(track.pan) || std::abs(track.pan) > 1 ||
            std::find(ids.begin(), ids.end(), track.id) != ids.end())
            throw std::runtime_error("轨道名称、ID、音色或混音无效");
        if (track.role != "melody" && track.role != "counter" && track.role != "accompaniment" && track.role != "bass" && track.role != "drums")
            throw std::runtime_error("轨道角色无效");
        ids.push_back(track.id);
        for (const auto& note : track.notes) {
            if (note.pitch < 0 || note.pitch > 127 || note.velocity < 1 || note.velocity > 127 ||
                !std::isfinite(note.start) || note.start < 0 || !std::isfinite(note.duration) || note.duration <= 0 ||
                note.start + note.duration > 64 * score.barBeats())
                throw std::runtime_error("音符超出工程范围");
        }
        count += track.notes.size();
    }
    if (count > 10000) throw std::runtime_error("工程最多10000音符");
}
struct Event {
    int64_t sample = 0;
    int track = 0, pitch = 60, velocity = 0;
    bool on = false;
};
// Compiled on the UI/worker thread, never in the audio callback. Region-crossing
// notes restart at offset 0; notes after a region end are never scheduled.
inline std::vector<Event> compile(const Score& score, double sampleRate, double from = 0, double to = -1) {
    validate(score);
    if (!std::isfinite(sampleRate) || sampleRate < 8000 || sampleRate > 384000 ||
        !std::isfinite(from) || from < 0 || !std::isfinite(to) || (to != -1 && to <= from))
        throw std::runtime_error("播放区间或采样率无效");
    const double end = to < 0 ? score.endBeat() : std::min(to, score.endBeat());
    const double samplesPerBeat = sampleRate * 60 / score.tempo;
    const bool anySolo = std::any_of(score.tracks.begin(), score.tracks.end(), [](const Track& t) { return t.solo; });
    std::vector<Event> events;
    for (size_t i = 0; i < score.tracks.size(); ++i) {
        const auto& track = score.tracks[i];
        if (track.mute || (anySolo && !track.solo)) continue;
        for (const auto& note : track.notes) {
            if (note.start >= end || note.start + note.duration <= from) continue;
            const auto start = std::llround((std::max(from, note.start) - from) * samplesPerBeat);
            const auto stop = std::max(start + 1, std::llround((std::min(end, note.start + note.duration) - from) * samplesPerBeat));
            events.push_back({start, static_cast<int>(i), note.pitch, note.velocity, true});
            events.push_back({stop, static_cast<int>(i), note.pitch, 0, false});
        }
    }
    std::stable_sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        if (a.sample != b.sample) return a.sample < b.sample;
        return a.on < b.on; // note-off before retrigger at exactly the same sample
    });
    return events;
}
// Single-reader cursor: zero allocations, waits or model calls in block dispatch.
class EventCursor {
public:
    void reset(const std::vector<Event>& source) noexcept { events = &source; index = 0; position = 0; }
    template<class Emit> void block(int frames, Emit emit) {
        if (frames <= 0 || events == nullptr) return;
        const auto end = position + frames;
        while (index < events->size() && (*events)[index].sample < end) {
            const auto& event = (*events)[index++];
            emit(event, static_cast<int>(event.sample - position));
        }
        position = end;
    }
    int64_t samplePosition() const noexcept { return position; }
private:
    const std::vector<Event>* events = nullptr;
    size_t index = 0;
    int64_t position = 0;
};
class History {
public:
    explicit History(Score initial) : current(std::move(initial)) { validate(current); }
    const Score& score() const { return current; }
    void commit(Score next) {
        validate(next);
        undoStack.push_back(current);
        if (undoStack.size() > 100) undoStack.erase(undoStack.begin());
        current = std::move(next); redoStack.clear();
    }
    bool undo() {
        if (undoStack.empty()) return false;
        redoStack.push_back(current); current = std::move(undoStack.back()); undoStack.pop_back(); return true;
    }
    bool redo() {
        if (redoStack.empty()) return false;
        undoStack.push_back(current); current = std::move(redoStack.back()); redoStack.pop_back(); return true;
    }
private:
    Score current;
    std::vector<Score> undoStack, redoStack;
};
}
