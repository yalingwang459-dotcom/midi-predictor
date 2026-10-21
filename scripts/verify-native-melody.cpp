// Actual native client + draft validator against a running real local model.
#include "AIClient.h"
#include "AISuggestion.h"
#include "ProjectIO.h"
#include <iostream>
int main(int argc,char** argv) {
    try {
        if(argc!=3) throw std::runtime_error("Usage: client source.json accepted-copy.json");
        juce::ScopedJuceInitialiser_GUI init;
        const auto source=studio::readProject(juce::File(juce::String::fromUTF8(argv[1])));
        const auto& melody=source.tracks.front();double first=melody.notes.front().start,last=0;
        for(const auto& n:melody.notes) {first=std::min(first,n.start);last=std::max(last,n.start+n.duration);}
        juce::var payload(new juce::DynamicObject());
        payload.getDynamicObject()->setProperty("project",studio::projectJson(source));
        payload.getDynamicObject()->setProperty("task","arrange_melody");
        payload.getDynamicObject()->setProperty("selected_track_id",juce::String(melody.id));
        payload.getDynamicObject()->setProperty("seed",47);
        bool done=false;juce::var response;juce::String failure;
        studio::AIClient client;
        if(!client.request(payload,false,[&](juce::var value,juce::String error){response=value;failure=error;done=true;})) throw std::runtime_error("Native client did not start");
        const auto deadline=juce::Time::getMillisecondCounterHiRes()+185000;
        while(!done && juce::Time::getMillisecondCounterHiRes()<deadline) juce::MessageManager::getInstance()->runDispatchLoopUntil(20);
        if(!done || failure.isNotEmpty()) throw std::runtime_error(failure.toStdString());
        if(response["arrangement_mode"].toString()!="selected_melody_full_band" || response["model"]["sha256"].toString().length()!=64) throw std::runtime_error("Incorrect arrangement backend");
        const auto next=studio::applyAccompaniment(source,melody.id,response,std::floor(first/4)*4,std::ceil((last-1e-8)/4)*4,{"epiano","bass","drums","guitar","pad"});
        if(next.tracks.size()!=source.tracks.size()+5) throw std::runtime_error("Five parts not appended");
        for(size_t t=0;t<source.tracks.size();++t) {
            if(next.tracks[t].notes.size()!=source.tracks[t].notes.size()) throw std::runtime_error("Original notes changed");
            for(size_t n=0;n<source.tracks[t].notes.size();++n) {
                const auto& a=source.tracks[t].notes[n];const auto& b=next.tracks[t].notes[n];
                if(a.pitch!=b.pitch || a.start!=b.start || a.duration!=b.duration || a.velocity!=b.velocity) throw std::runtime_error("Original melody edited");
            }
        }
        studio::History history(source);history.commit(next);history.undo();
        if(history.score().tracks.size()!=source.tracks.size()) throw std::runtime_error("Atomic undo failed");
        studio::writeProject(juce::File(juce::String::fromUTF8(argv[2])),next);
        std::cout<<"Real native POST + learned five-part response + atomic draft/undo + unchanged input melody passed\n";
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
