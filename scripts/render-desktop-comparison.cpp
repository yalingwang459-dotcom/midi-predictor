// Offline comparison through the same renderer used by the native application.
#include "ProjectIO.h"
#include "StudioEngine.h"
#include <iostream>
int main(int argc,char** argv) {
    try {
        if(argc!=5) throw std::runtime_error("Usage: render project.json bank.sf2|legacy output.wav gain");
        auto score=studio::readProject(juce::File(juce::String::fromUTF8(argv[1])));
        studio::StudioEngine engine;
        if(std::string(argv[2])!="legacy") engine.loadSoundFont(juce::File(juce::String::fromUTF8(argv[2])));
        else engine.useSoundFont(false);
        engine.setRoom(false);engine.load(score);engine.prepareToPlay(256,44100);
        const int frames=static_cast<int>(std::ceil((score.endBeat()*60/score.tempo+1.1)*44100));
        juce::AudioBuffer<float> output(2,frames),block(2,256);
        double energy=0,peak=0;
        for(int at=0;at<frames;at+=256) {
            const int count=std::min(256,frames-at);engine.getNextAudioBlock({&block,0,count});
            for(int c=0;c<2;++c) for(int n=0;n<count;++n) {
                const auto sample=block.getSample(c,n);output.setSample(c,at+n,sample);
                energy+=sample*sample;peak=std::max(peak,std::abs(static_cast<double>(sample)));
            }
        }
        const float gain=std::stof(argv[4]);
        if(!std::isfinite(gain)||gain<=0||peak*gain>.98) throw std::runtime_error("Invalid gain/clipping");
        output.applyGain(gain);
        juce::File file(juce::String::fromUTF8(argv[3])); auto stream=file.createOutputStream();
        if(!stream) throw std::runtime_error("Cannot open output");stream->setPosition(0);stream->truncate();
        juce::WavAudioFormat format;
        std::unique_ptr<juce::AudioFormatWriter> writer(format.createWriterFor(stream.release(),44100,2,24,{},0));
        if(!writer || !writer->writeFromAudioSampleBuffer(output,0,frames)) throw std::runtime_error("WAV write failed");
        std::cout<<"{\"frames\":"<<frames<<",\"raw_rms\":"<<std::sqrt(energy/(frames*2))<<",\"raw_peak\":"<<peak<<",\"gain\":"<<gain<<"}\n";
        return energy>.001?0:1;
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
