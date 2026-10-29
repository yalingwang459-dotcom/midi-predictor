#include "ProjectIO.h"
#include "StudioEngine.h"
#include "AISuggestion.h"
#include "NextNoteSuggestion.h"
#include <iostream>
int main(int argc, char** argv) {
    const auto directory=juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile(juce::Uuid().toString());
    directory.createDirectory();
    try {
        studio::Score score; score.tempo=110;
        studio::Track a; a.id="lead"; a.notes={{60,0,1,80},{67,1,1,100}};
        studio::Track b; b.id="bass"; b.instrument="bass"; b.notes={{36,0,2,60}};
        score.tracks={a,b}; score.chords="C | G";score.harmonyStartBar=2;score.harmonyBars=2;score.harmonyGuidance=false;
        // Exercise the exact helper used by both Tab/button acceptance and preview.
        juce::var next=juce::JSON::parse(R"({"kind":"next_note","track_id":"lead","notes":[{"pitch":69,"start_beat":2,"duration_beats":0.5,"velocity":85}],"model":{"ready":true,"model":"midi-model-tv2o-medium","sha256":"82ac8b2217f8f66f79737e444fe60c686d3cbfee54b0c8ef717f701213bbbb83"}})");
        auto motif=juce::JSON::parse(juce::JSON::toString(next));
        auto* motifInfo=new juce::DynamicObject();motifInfo->setProperty("ready",true);motifInfo->setProperty("model","motif-plan-semi-markov-v1");
        motifInfo->setProperty("sha256","31b0992ee5193e8997af5cadc7e73ccb5508026be4837fb3b1e5c3b3487607a8");motifInfo->setProperty("trained_steps",512);motifInfo->setProperty("decoding_policy","posterior-episode-plan-v2");
        motif.getDynamicObject()->setProperty("model",juce::var(motifInfo));
        studio::readNextNote(score,"lead",motif,"lightweight-note");
        bool badMotif=false;try {studio::readNextNote(score,"lead",motif,"interval-note-gru-v2");}catch(...) {badMotif=true;}
        if(!badMotif)throw std::runtime_error("New model masqueraded as old GRU");
        motifInfo->setProperty("sha256",juce::String::repeatedString("0",64));badMotif=false;try {studio::readNextNote(score,"lead",motif,"lightweight-note");}catch(...) {badMotif=true;}
        if(!badMotif)throw std::runtime_error("Unverified motif weights accepted");
        const auto nextNote=studio::readNextNote(score,"lead",next);
        const auto preview=studio::withNextNote(score,"lead",nextNote);
        if(score.tracks[0].notes.size()!=2 || preview.tracks[0].notes.size()!=3 || preview.tracks[1].notes.size()!=1) throw std::runtime_error("Preview changed original score or other track");
        studio::History singleHistory(score);singleHistory.commit(preview);
        const auto acceptedFile=directory.getChildFile("accepted.json");
        studio::writeProject(acceptedFile,singleHistory.score());
        const auto accepted=studio::readProject(acceptedFile);
        if(accepted.tracks[0].notes.size()!=3 || accepted.tracks[0].notes.back().pitch!=69) throw std::runtime_error("Accepted note not saved");
        if(!singleHistory.undo() || singleHistory.score().tracks[0].notes.size()!=2 || !singleHistory.redo() || singleHistory.score().tracks[0].notes.size()!=3) throw std::runtime_error("Single-note undo/redo failed");
        for(const auto* field:{"pitch","velocity","duration_beats","start_beat"}) {
            const auto original=next["notes"][0][field];
            next["notes"][0].getDynamicObject()->setProperty(field,field==std::string("pitch") ? juce::var(60.5) : field==std::string("velocity") ? juce::var(true) : juce::var(-1));
            bool invalid=false;try { studio::readNextNote(score,"lead",next); } catch(...) {invalid=true;}
            if(!invalid) throw std::runtime_error("Invalid next-note field accepted");
            next["notes"][0].getDynamicObject()->setProperty(field,original);
        }
        bool wrongTrack=false;try {studio::readNextNote(score,"bass",next);} catch(...) {wrongTrack=true;}
        if(!wrongTrack) throw std::runtime_error("Prediction accepted onto wrong track");
        std::cout<<"One-note preview, accept, save, undo/redo, invalid fields and wrong-track rejection passed\n";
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
        // Multiple new instrument tracks must be an atomic draft, not melody
        // replacement or an incremental mutation when a later part is invalid.
        juce::var arrangement(new juce::DynamicObject());
        arrangement.getDynamicObject()->setProperty("kind","accompaniment");
        arrangement.getDynamicObject()->setProperty("source_track_id","lead");
        arrangement.getDynamicObject()->setProperty("start_beat",0.0);
        arrangement.getDynamicObject()->setProperty("end_beat",4.0);
        juce::Array<juce::var> parts;
        for(const auto& instrument:std::vector<std::string>{"guitar","bass","strings"}) {
            juce::var part(new juce::DynamicObject());
            part.getDynamicObject()->setProperty("instrument",juce::String(instrument));
            part.getDynamicObject()->setProperty("name",juce::String(instrument));
            part.getDynamicObject()->setProperty("volume",.5);
            part.getDynamicObject()->setProperty("pan",0.0);
            part.getDynamicObject()->setProperty("notes",notes);
            parts.add(part);
        }
        arrangement.getDynamicObject()->setProperty("tracks",parts);
        const auto arranged=studio::applyAccompaniment(score,"lead",arrangement,0,4,{"guitar","bass","strings"});
        if(arranged.tracks.size()!=5 || score.tracks.size()!=2 || arranged.tracks[0].notes.size()!=2 || arranged.tracks[1].notes.size()!=1 || arranged.tracks[2].instrument!="guitar")
            throw std::runtime_error("Multitrack draft did not preserve existing score");
        const auto multiMidi=directory.getChildFile("arrangement.mid");
        studio::writeMidi(multiMidi,arranged);const auto multiImported=studio::readMidi(multiMidi);
        if(multiImported.tracks.size()!=5 || multiImported.tracks[2].instrument!="guitar" || multiImported.tracks[4].instrument!="strings")
            throw std::runtime_error("Multitrack MIDI lost instrument programs");
        studio::writeProject(json,arranged);const auto multiRestored=studio::readProject(json);
        if(multiRestored.harmonyStartBar!=2 || multiRestored.harmonyBars!=2 || multiRestored.harmonyGuidance || multiRestored.chords!="C | G") throw std::runtime_error("Harmony settings lost in project roundtrip");
        if(multiRestored.tracks.size()!=5 || multiRestored.tracks[0].notes.size()!=score.tracks[0].notes.size())
            throw std::runtime_error("Multitrack JSON save lost original melody");
        studio::History arranging(score);arranging.commit(arranged);arranging.undo();
        if(arranging.score().tracks.size()!=2) throw std::runtime_error("Multitrack acceptance was not one undoable edit");
        arranging.redo();
        if(arranging.score().tracks.size()!=5) throw std::runtime_error("Multitrack redo lost instruments");
        parts.getReference(2).getDynamicObject()->setProperty("instrument","guitar");
        arrangement.getDynamicObject()->setProperty("tracks",parts);
        rejected=false;try{studio::applyAccompaniment(score,"lead",arrangement,0,4,{"guitar","bass","strings"});}catch(...){rejected=true;}
        if(!rejected || score.tracks.size()!=2) throw std::runtime_error("Malformed later part was partially accepted");
        juce::Array<juce::var> fullBand;
        for(const auto& instrument:std::vector<std::string>{"epiano","bass","drums","guitar","pad"}) {
            juce::var part(new juce::DynamicObject());
            part.getDynamicObject()->setProperty("instrument",juce::String(instrument));
            part.getDynamicObject()->setProperty("name",juce::String(instrument));
            part.getDynamicObject()->setProperty("volume",.5);part.getDynamicObject()->setProperty("pan",0.0);
            part.getDynamicObject()->setProperty("notes",notes);fullBand.add(part);
        }
        arrangement.getDynamicObject()->setProperty("tracks",fullBand);
        const auto full=studio::applyAccompaniment(score,"lead",arrangement,0,4,{"epiano","bass","drums","guitar","pad"});
        if(full.tracks.size()!=7 || full.tracks[0].notes.size()!=score.tracks[0].notes.size() || full.tracks[1].notes.size()!=score.tracks[1].notes.size()) throw std::runtime_error("One-click arrangement did not append five parts atomically");
        studio::History fullHistory(score);fullHistory.commit(full);fullHistory.undo();
        if(fullHistory.score().tracks.size()!=2) throw std::runtime_error("Full arrangement undo lost original tracks");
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
        if(argc!=2) throw std::runtime_error("Missing SF2 fixture path");
        engine.loadSoundFont(juce::File(argv[1]));
        if(!engine.hasSoundFont()) throw std::runtime_error("SF2 not loaded");
        // Exercise the complete GM sample bank, real velocity response, drums,
        // stereo pan and sample-offset events through the actual engine.
        for(const auto* id:{"piano","epiano","guitar","bass","strings","pad","drums"}) {
            auto probe=score; probe.bars=1; probe.tracks.resize(1); probe.tracks[0].instrument=id;
            probe.tracks[0].notes={{id==std::string("drums")?38:60,.13,.35,95}};
            engine.load(probe); engine.prepareToPlay(257,48000);
            double fontEnergy=0;
            for(int block=0;block<400;++block) {
                engine.getNextAudioBlock({&buffer,0,257});
                for(int c=0;c<2;++c) for(int n=0;n<257;++n) {
                    const auto x=buffer.getSample(c,n);
                    if(!std::isfinite(x) || std::abs(x)>.981) throw std::runtime_error("Invalid SF2 PCM");
                    fontEnergy+=x*x;
                    if(static_cast<int64_t>(block)*257+n < std::llround(.13*60/probe.tempo*48000) && x!=0) throw std::runtime_error("SF2 note played before its scheduled sample");
                }
            }
            if(fontEnergy<.001) throw std::runtime_error("SF2 instrument silent");
            engine.releaseResources();engine.getNextAudioBlock({&buffer,0,257});
            if(buffer.getMagnitude(0,257)!=0) throw std::runtime_error("SF2 stop failed");
        }
        bool badFont=false;try { engine.loadSoundFont(directory.getChildFile("missing.sf2")); } catch(...) { badFont=true; }
        if(!badFont || !engine.hasSoundFont()) throw std::runtime_error("Failed font replacement lost original bank");
        engine.useSoundFont(false);engine.setRoom(true);engine.load(score);engine.prepareToPlay(257,48000);
        double roomEnergy=0;
        for(int i=0;i<400;++i) {engine.getNextAudioBlock({&buffer,0,257});roomEnergy+=buffer.getRMSLevel(0,0,257);}
        if(roomEnergy<.001) throw std::runtime_error("Legacy comparison/reverb silent");
        engine.releaseResources();
        directory.deleteRecursively();
    } catch(const std::exception& error) { directory.deleteRecursively(); std::cerr<<error.what()<<'\n'; return 1; }
}
