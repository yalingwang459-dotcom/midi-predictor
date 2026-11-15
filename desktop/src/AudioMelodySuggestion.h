#pragma once
#include "ProjectIO.h"
namespace studio {
// Always append a draft track; acceptance is a separate History commit.
inline Score readAudioMelody(const Score& source, const juce::var& result, const std::string& id) {
    auto score=source;
    const auto* notes=result["notes"].getArray();
    if(result["kind"].toString()!="audio_melody" || !notes || notes->isEmpty() || notes->size()>10000 ||
       result["model"]["sha256"].toString()!="2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec" ||
       static_cast<double>(result["tempo"])!=source.tempo || static_cast<int>(result["numerator"])!=source.numerator || static_cast<int>(result["denominator"])!=source.denominator)
        throw std::runtime_error("音频转写格式、模型或工程速度不符；原工程保留");
    Track track;track.id=id;track.name="音频旋律草稿"; double end=0;
    for(const auto& item:*notes) {
        for(const auto* field:{"pitch","start_beat","duration_beats","velocity"}) {
            const auto v=item[field];
            if((!v.isInt() && !v.isInt64() && !v.isDouble()) || !std::isfinite(static_cast<double>(v)))
                throw std::runtime_error("转写音符数值无效");
        }
        const double pitch=item["pitch"],velocity=item["velocity"],start=item["start_beat"],duration=item["duration_beats"];
        if(std::floor(pitch)!=pitch || std::floor(velocity)!=velocity || pitch<0 || pitch>127 || velocity<1 || velocity>127 || start+1e-7<end || duration<=0)
            throw std::runtime_error("转写旋律不是有效的单声部音符");
        track.notes.push_back({static_cast<int>(pitch),start,duration,static_cast<int>(velocity)});end=start+duration;
    }
    score.bars=std::max(score.bars,static_cast<int>(std::ceil(end/score.barBeats())));
    score.tracks.push_back(track); validate(score); return score;
}
}
