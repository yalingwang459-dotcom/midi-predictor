#include "AIClient.h"
#include "AudioMelodySuggestion.h"
#include "NextNoteSuggestion.h"
#include <iostream>
int main(int argc,char** argv) {
 try {
    if(argc!=2) throw std::runtime_error("audio.wav");
    juce::ScopedJuceInitialiser_GUI init;
    studio::Score source;studio::Track original;original.id="original";original.notes={{72,0,.5,80}};source.tracks.push_back(original);
    auto call=[](juce::var payload) {
        bool done=false;juce::var result;juce::String error;studio::AIClient client;
        if(!client.request(payload,false,[&](juce::var r,juce::String e) {result=r;error=e;done=true;})) throw std::runtime_error("busy");
        const auto end=juce::Time::getMillisecondCounterHiRes()+30000;
        while(!done && juce::Time::getMillisecondCounterHiRes()<end) juce::MessageManager::getInstance()->runDispatchLoopUntil(10);
        if(!done || error.isNotEmpty()) throw std::runtime_error(error.toStdString());
        return result;
    };
    juce::var payload(new juce::DynamicObject());auto* p=payload.getDynamicObject();
    p->setProperty("task","transcribe_audio");p->setProperty("audio_path",juce::String::fromUTF8(argv[1]));p->setProperty("tempo",source.tempo);p->setProperty("numerator",source.numerator);p->setProperty("denominator",source.denominator);
    const auto result=call(payload);const auto draft=studio::readAudioMelody(source,result,"transcribed");
    if(draft.tracks.size()!=2 || draft.tracks.back().notes.size()!=5 || source.tracks.size()!=1 || source.tracks.front().notes.size()!=1) throw std::runtime_error("draft changed original or wrong notes");
    auto damaged=juce::JSON::parse(juce::JSON::toString(result));damaged["notes"].getArray()->getReference(0).getDynamicObject()->setProperty("pitch",60.5);
    bool rejected=false;try {studio::readAudioMelody(source,damaged,"new");}catch(...) {rejected=true;}if(!rejected) throw std::runtime_error("fractional pitch accepted");
    damaged=juce::JSON::parse(juce::JSON::toString(result));damaged["notes"].getArray()->getReference(1).getDynamicObject()->setProperty("start_beat",0.0);
    rejected=false;try {studio::readAudioMelody(source,damaged,"new");}catch(...) {rejected=true;}if(!rejected) throw std::runtime_error("overlap accepted");
    damaged=juce::JSON::parse(juce::JSON::toString(result));damaged["model"].getDynamicObject()->setProperty("sha256","wrong");
    rejected=false;try {studio::readAudioMelody(source,damaged,"new");}catch(...) {rejected=true;}if(!rejected) throw std::runtime_error("wrong model accepted");
    studio::History history(source);history.commit(draft);
    const auto tmp=juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(juce::Uuid().toString());tmp.createDirectory();
    const auto midi=tmp.getChildFile("audio.mid"),project=tmp.getChildFile("audio.json");
    studio::writeMidi(midi,history.score());studio::writeProject(project,history.score());
    if(studio::readProject(project).tracks.back().notes.size()!=5 || studio::readMidi(midi).tracks.back().notes.size()!=5) throw std::runtime_error("save/export lost notes");
    if(!history.undo() || history.score().tracks.size()!=1 || !history.redo() || history.score().tracks.size()!=2) throw std::runtime_error("undo/redo failed");
    juce::var next(new juce::DynamicObject());p=next.getDynamicObject();p->setProperty("task","next_note");p->setProperty("note_model","research-control-17");p->setProperty("project",studio::projectJson(history.score()));p->setProperty("selected_track_id","transcribed");
    const auto prediction=call(next);const auto note=studio::readNextNote(history.score(),"transcribed",prediction,"research-control-17");
    const auto accepted=studio::withNextNote(history.score(),"transcribed",note,true);
    if(accepted.tracks.back().notes.size()!=6) throw std::runtime_error("next note not appended");
    tmp.deleteRecursively();
    std::cout<<"Real audio HTTP -> draft -> accept -> save/MIDI -> undo/redo -> next-note HTTP passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
