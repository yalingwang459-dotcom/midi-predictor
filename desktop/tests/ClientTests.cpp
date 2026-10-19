#include "AIClient.h"
#include <iostream>
int main() {
    juce::ScopedJuceInitialiser_GUI init;
    bool done=false; juce::String error; juce::var reply;
    {
        studio::AIClient client;
        if (!client.request({},true,[&](juce::var value,juce::String failure) { reply=value;error=failure;done=true; })) return 1;
        const auto deadline=juce::Time::getMillisecondCounterHiRes()+7000;
        while(!done && juce::Time::getMillisecondCounterHiRes()<deadline)
            juce::MessageManager::getInstance()->runDispatchLoopUntil(20);
    }
    if(!done || error.isNotEmpty() || reply["model"].toString()!="protocol-test-fixture") {
        std::cerr<<"Native HTTP fixture failed: "<<error<<'\n';return 1;
    }
    std::cout<<"Native background HTTP + UI callback passed (protocol fixture, not music inference)\n";
}
