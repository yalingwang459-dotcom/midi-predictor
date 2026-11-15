#pragma once
#include "ProjectIO.h"
#include "ResearchModels.h"
namespace studio {
inline bool verifiedMotifModel(const juce::var& model) {
    return static_cast<bool>(model["ready"]) && model["model"].toString()=="motif-plan-semi-markov-v1"
        && model["sha256"].toString()=="31b0992ee5193e8997af5cadc7e73ccb5508026be4837fb3b1e5c3b3487607a8"
        && static_cast<int>(model["trained_steps"])==512 && model["decoding_policy"].toString()=="posterior-episode-plan-v2";
}

// Shared by preview and acceptance: one validated note on the original track.
inline Score withNextNote(const Score& source, const std::string& trackId, const Note& note, bool rawResearch = false) {
    auto score=source;
    auto track=std::find_if(score.tracks.begin(),score.tracks.end(),[&](const Track& t){return t.id==trackId;});
    if(track==score.tracks.end() || track->notes.empty() || track->instrument=="drums")
        throw std::runtime_error("预测所属轨道已改变，请重新预测");
    double end=0;for(const auto& previous:track->notes) end=std::max(end,previous.start+previous.duration);
    double lastStart=-1;for(const auto& previous:track->notes)lastStart=std::max(lastStart,previous.start);
    if(!std::isfinite(note.start) || !std::isfinite(note.duration) || note.duration<=0 ||
       (rawResearch ? note.start<=lastStart : (note.start+1e-6<end || note.start>end+2.000001 || note.duration>4.000001)))
        throw std::runtime_error("预测音符超出单音补全范围");
    track->notes.push_back(note);validate(score);return score;
}
inline Note readNextNote(const Score& source, const std::string& id, const juce::var& result, const std::string& expectedModel = {}) {
    const auto* notes=result["notes"].getArray();
    if(result["kind"].toString()!="next_note" || result["track_id"].toString()!=juce::String(id) || !notes || notes->size()!=1)
        throw std::runtime_error("单音符预测格式或轨道不符");
    const auto model=result["model"];
    const auto name=model["model"].toString(),hash=model["sha256"].toString();
    const bool original=name=="midi-model-tv2o-medium" && hash=="82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83";
    const bool learned=name=="interval-note-gru-v2" && hash=="e7206395b721e41594ed03d0c51a4b50f4974ac68ecff32d515f4e35b35de1d7" && static_cast<int>(model["trained_steps"])==2220;
    const bool motif=verifiedMotifModel(model),research=verifiedResearchModel(model),family=expectedModel=="lightweight-note";
    if(!static_cast<bool>(model["ready"]) || (!original && !learned && !motif && !research) ||
       (family ? (!learned && !motif) : (!expectedModel.empty() && name!=juce::String(expectedModel))))
        throw std::runtime_error("预测模型与所选模型不符或权重未验证，请重启本次更新的音符补全AI服务");
    const auto n=(*notes)[0];
    for(const auto* field:{"pitch","start_beat","duration_beats","velocity"}) {
        const auto v=n[field];
        if((!v.isInt() && !v.isInt64() && !v.isDouble()) || !std::isfinite(static_cast<double>(v)))
            throw std::runtime_error("预测音符数值无效");
    }
    const double pitch=n["pitch"],velocity=n["velocity"];
    if(pitch<0 || pitch>127 || velocity<1 || velocity>127 || std::floor(pitch)!=pitch || std::floor(velocity)!=velocity)
        throw std::runtime_error("预测音高或力度须为有效整数");
    Note note{static_cast<int>(pitch),static_cast<double>(n["start_beat"]),static_cast<double>(n["duration_beats"]),static_cast<int>(velocity)};
    withNextNote(source,id,note,research);return note;
}
}
