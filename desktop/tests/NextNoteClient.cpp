#include "AIClient.h"
#include "NextNoteSuggestion.h"
#include <iostream>
int main(int argc,char** argv) {
    try {
        if(argc!=4 && argc!=5) throw std::runtime_error("source.json accepted.json interval|legacy|motif");
        juce::ScopedJuceInitialiser_GUI init;
        const auto source=studio::readProject(juce::File(juce::String::fromUTF8(argv[1])));
        const auto id=source.tracks.front().id;
        const std::string choice=argv[3],expected=choice.rfind("research-",0)==0 ? choice : choice=="motif" ? "motif-plan-semi-markov-v1" : choice=="interval" ? "interval-note-gru-v2" : "midi-model-tv2o-medium";
        juce::var payload(new juce::DynamicObject());payload.getDynamicObject()->setProperty("task","next_note");
        payload.getDynamicObject()->setProperty("note_model",juce::String(choice=="motif" ? "interval" : choice));
        payload.getDynamicObject()->setProperty("project",studio::projectJson(source));
        payload.getDynamicObject()->setProperty("selected_track_id",juce::String(id));
        payload.getDynamicObject()->setProperty("reduce_repetition",false);
        if(argc==5)payload.getDynamicObject()->setProperty("melody_policy",juce::JSON::parse(juce::File(juce::String::fromUTF8(argv[4]))));
        bool done=false;juce::var result;juce::String failure;studio::AIClient client;
        if(!client.request(payload,false,[&](juce::var r,juce::String error){result=r;failure=error;done=true;})) throw std::runtime_error("Client busy");
        const auto end=juce::Time::getMillisecondCounterHiRes()+35000;
        while(!done && juce::Time::getMillisecondCounterHiRes()<end)juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
        if(!done || failure.isNotEmpty()) throw std::runtime_error(failure.toStdString());
        if(argc==5 && !static_cast<bool>(result["explanation"]["melody_policy"]["enabled"])) throw std::runtime_error("Policy not applied");
        const auto note=studio::readNextNote(source,id,result,expected);
        if(choice.rfind("research-",0)==0) {
            auto tampered=juce::JSON::parse(juce::JSON::toString(result));
            tampered["model"].getDynamicObject()->setProperty("sha256",juce::String::repeatedString("0",64));
            bool rejected=false;try {studio::readNextNote(source,id,tampered,expected);} catch(...) {rejected=true;}
            if(!rejected)throw std::runtime_error("Unverified research weights accepted");
            const auto& last=source.tracks.front().notes.back();
            studio::Note overlap{60,last.start+0.1,last.duration,80};
            studio::withNextNote(source,id,overlap,true);
            bool oldRejected=false;try {studio::withNextNote(source,id,overlap);} catch(...) {oldRejected=true;}
            if(!oldRejected)throw std::runtime_error("Legacy timing restriction changed");
        }
        const auto preview=studio::withNextNote(source,id,note,choice.rfind("research-",0)==0);
        if(source.tracks.front().notes.size()+1!=preview.tracks.front().notes.size()) throw std::runtime_error("Not exactly one accepted note");
        studio::History history(source);history.commit(preview);
        studio::writeProject(juce::File(juce::String::fromUTF8(argv[2])),history.score());
        if(!history.undo() || juce::JSON::toString(studio::projectJson(history.score()))!=juce::JSON::toString(studio::projectJson(source))) throw std::runtime_error("Undo changed original");
        if(!history.redo() || history.score().tracks.front().notes.size()!=preview.tracks.front().notes.size()) throw std::runtime_error("Redo failed");
        bool mismatch=false;try {studio::readNextNote(source,id,result,choice=="interval" ? "midi-model-tv2o-medium" : "interval-note-gru-v2");} catch(...) {mismatch=true;}
        if(!mismatch) throw std::runtime_error("Silent model switch accepted");
        std::cout<<expected<<": native HTTP, one-note validation, accept/save, undo/redo and model mismatch rejection passed\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
