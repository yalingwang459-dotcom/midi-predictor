#pragma once
#include "Score.h"
#include <juce_core/juce_core.h>
namespace studio {
inline Score applySuggestion(const Score& original, const std::string& id, const juce::var& response) {
    if (!response.isObject() || response["track_id"].toString().toStdString()!=id || !response["notes"].isArray())
        throw std::runtime_error("模型声部或建议格式不符");
    Score next=original;
    auto target=std::find_if(next.tracks.begin(),next.tracks.end(),[&](const Track& t) { return t.id==id; });
    if(target==next.tracks.end() || target->notes.empty()) throw std::runtime_error("续写目标不存在或没有音符");
    const auto number=[](const juce::var& v) {
        if (!v.isInt() && !v.isInt64() && !v.isDouble()) throw std::runtime_error("模型音符字段不是数字");
        const double n=static_cast<double>(v);
        if(!std::isfinite(n)) throw std::runtime_error("模型返回了非有限音符");
        return n;
    };
    double endOriginal=0;
    for(const auto& n:target->notes) endOriginal=std::max(endOriginal,n.start+n.duration);
    const double start=std::ceil((endOriginal-1e-8)/next.barBeats())*next.barBeats();
    if (std::abs(number(response["start_beat"])-start)>1e-6 || std::abs(number(response["end_beat"])-(start+next.barBeats()))>1e-6)
        throw std::runtime_error("模型续写区间与请求不符");
    const auto& notes=*response["notes"].getArray();
    if(notes.isEmpty() || notes.size()>128) throw std::runtime_error("模型续写为空或超过128个音符");
    for(const auto& v:notes) {
        if(!v.isObject()) throw std::runtime_error("模型音符格式无效");
        const double p=number(v["pitch"]), velocity=number(v["velocity"]);
        if(p!=std::floor(p) || p<0 || p>127 || velocity!=std::floor(velocity) || velocity<1 || velocity>127)
            throw std::runtime_error("模型音高或力度无效");
        Note n {static_cast<int>(p),number(v["start_beat"]),number(v["duration_beats"]),static_cast<int>(velocity)};
        if(n.start<start-1e-6 || n.duration<=0 || n.start+n.duration>start+next.barBeats()+1e-6)
            throw std::runtime_error("模型音符超出续写区间");
        for(const auto& old:target->notes) if(old.pitch==n.pitch && old.start<n.start+n.duration-1e-6 && n.start<old.start+old.duration-1e-6)
            throw std::runtime_error("模型生成同音高重叠；没有修改原工程");
        target->notes.push_back(n);
    }
    next.bars=std::max(next.bars,static_cast<int>(std::ceil((start+next.barBeats())/next.barBeats())));
    validate(next); return next;
}

inline Score applyAccompaniment(const Score& original, const std::string& sourceId,
                               const juce::var& response, double start, double end,
                               const std::vector<std::string>& instruments) {
    if(!response.isObject() || response["kind"].toString()!="accompaniment" ||
       response["source_track_id"].toString().toStdString()!=sourceId || !response["tracks"].isArray())
        throw std::runtime_error("多乐器建议格式或旋律轨标识不符");
    const auto number=[](const juce::var& v) {
        if(!v.isInt() && !v.isInt64() && !v.isDouble()) throw std::runtime_error("编配音符字段不是数字");
        const double result=static_cast<double>(v);
        if(!std::isfinite(result)) throw std::runtime_error("编配字段不是有限数值");
        return result;
    };
    if(start<0 || end<=start || std::abs(number(response["start_beat"])-start)>1e-6 ||
       std::abs(number(response["end_beat"])-end)>1e-6 || end>64*original.barBeats())
        throw std::runtime_error("编配区间与请求不符");
    const auto& parts=*response["tracks"].getArray();
    if(instruments.empty() || instruments.size()>5 || parts.size()!=static_cast<int>(instruments.size()) || original.tracks.size()+instruments.size()>16)
        throw std::runtime_error("模型没有返回所有选定乐器，或轨道数量超限");
    if(std::none_of(original.tracks.begin(),original.tracks.end(),[&](const Track& t){return t.id==sourceId;}))
        throw std::runtime_error("原旋律轨不存在");
    Score next=original;
    std::vector<std::string> found;
    int total=0;
    for(const auto& part:parts) {
        Track track;
        track.instrument=part["instrument"].toString().toStdString();
        if(!part.isObject() || !instrumentSupported(track.instrument) ||
           std::find(instruments.begin(),instruments.end(),track.instrument)==instruments.end() ||
           std::find(found.begin(),found.end(),track.instrument)!=found.end() || !part["notes"].isArray())
            throw std::runtime_error("返回了未请求、重复或无效乐器");
        found.push_back(track.instrument);
        track.id=juce::Uuid().toString().toStdString();
        track.name=part["name"].toString().toStdString();
        track.role=track.instrument=="bass" ? "bass" : track.instrument=="drums" ? "drums" : "accompaniment";
        track.volume=number(part["volume"]); track.pan=number(part["pan"]);
        const auto& notes=*part["notes"].getArray();
        if(notes.isEmpty() || (total+=notes.size())>1024) throw std::runtime_error("编配音符为空或超过1024个");
        for(const auto& v:notes) {
            const double pitch=number(v["pitch"]), velocity=number(v["velocity"]);
            if(!v.isObject() || pitch!=std::floor(pitch) || pitch<0 || pitch>127 || velocity!=std::floor(velocity) || velocity<1 || velocity>127)
                throw std::runtime_error("编配音高或力度无效");
            Note note{static_cast<int>(pitch),number(v["start_beat"]),number(v["duration_beats"]),static_cast<int>(velocity)};
            if(note.start<start-1e-6 || note.duration<=0 || note.start+note.duration>end+1e-6)
                throw std::runtime_error("编配音符超出指定小节");
            for(const auto& old:track.notes)
                if(old.pitch==note.pitch && old.start<note.start+note.duration-1e-6 && note.start<old.start+old.duration-1e-6)
                    throw std::runtime_error("编配出现同音重叠；原工程未改动");
            track.notes.push_back(note);
        }
        next.tracks.push_back(std::move(track));
    }
    next.bars=std::max(next.bars,static_cast<int>(std::ceil(end/next.barBeats())));
    validate(next); return next;
}
}
