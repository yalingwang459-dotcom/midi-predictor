#include "ProjectIO.h"
#include "StudioEngine.h"
#include "AISuggestion.h"
#include <iostream>
int main() {
    const auto directory=juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(juce::Uuid().toString());
    directory.createDirectory();
    try {
        studio::Score score; score.tempo=110;
        studio::Track a; a.id="lead"; a.notes={{60,0,1,80},{67,1,1,100}};
        studio::Track b; b.id="bass"; b.instrument="bass"; b.notes={{36,0,2,60}};
        score.tracks={a,b};
        const auto json=directory.getChildFile("roundtrip.json");
        studio::writeProject(json,score); const auto restored=studio::readProject(json);
        if(restored.tracks.size()!=2 || restored.tracks[1].instrument!="bass" || restored.tracks[0].notes[1].velocity!=100)
            throw std::runtime_error("JSON roundtrip failed");
        const auto midi=directory.getChildFile("roundtrip.mid");
        studio::writeMidi(midi,score); const auto imported=studio::readMidi(midi);
        if(imported.tracks.size()!=2 || std::abs(imported.tempo-110)>0.01 || imported.tracks[0].notes.size()!=2 || imported.tracks[1].instrument!="bass")
            throw std::runtime_error("MIDI roundtrip failed");
        json.replaceWithText("{\"version\":1}");
        bool rejected=false; try { studio::readProject(json); } catch(...) {rejected=true;}
        if(!rejected) throw std::runtime_error("Broken JSON accepted");
        juce::var response(new juce::DynamicObject());
        response.getDynamicObject()->setProperty("track_id","lead");
        response.getDynamicObject()->setProperty("start_beat",4.0);
        response.getDynamicObject()->setProperty("end_beat",8.0);
        juce::var generated(new juce::DynamicObject());
        generated.getDynamicObject()->setProperty("pitch",72);
        generated.getDynamicObject()->setProperty("velocity",80);
        generated.getDynamicObject()->setProperty("start_beat",4.0);
        generated.getDynamicObject()->setProperty("duration_beats",1.0);
        juce::Array<juce::var> notes; notes.add(generated);
        response.getDynamicObject()->setProperty("notes",notes);
        const auto suggestion=studio::applySuggestion(score,"lead",response);
        if(score.tracks[0].notes.size()!=2 || suggestion.tracks[0].notes.size()!=3 || suggestion.tracks[1].notes.size()!=score.tracks[1].notes.size())
            throw std::runtime_error("AI draft mutated original or other tracks");
        studio::History history(score); history.commit(suggestion); history.undo();
        if(history.score().tracks[0].notes.size()!=2) throw std::runtime_error("AI accept/undo failed");
        generated.getDynamicObject()->setProperty("start_beat",0.0);
        rejected=false; try { studio::applySuggestion(score,"lead",response); } catch(...) { rejected=true; }
        if(!rejected) throw std::runtime_error("AI overwrote original time range");
        studio::StudioEngine engine;
        engine.load(score); engine.prepareToPlay(257,48000);
        juce::AudioBuffer<float> buffer(2,257);
        double energy=0;
        for(int i=0;i<900;++i) {
            engine.getNextAudioBlock({&buffer,0,257});
            for(int c=0;c<2;++c) for(int n=0;n<257;++n) {
                const auto x=buffer.getSample(c,n);
                if(!std::isfinite(x) || std::abs(x)>1) throw std::runtime_error("Invalid PCM");
                energy+=x*x;
            }
        }
        if(energy<0.001) throw std::runtime_error("Sampler produced silence");
        engine.releaseResources(); engine.getNextAudioBlock({&buffer,0,257});
        if(buffer.getMagnitude(0,257)!=0) throw std::runtime_error("Stop did not silence output");
        std::cout<<"JSON/MIDI roundtrip, invalid project rejection, actual MP3 decode, stereo mix and stop passed; PCM energy "<<energy<<'\n';
        directory.deleteRecursively();
    } catch(const std::exception& error) { directory.deleteRecursively(); std::cerr<<error.what()<<'\n'; return 1; }
}
