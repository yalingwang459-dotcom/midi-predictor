#pragma once
#include "Score.h"
#include <juce_audio_formats/juce_audio_formats.h>
namespace studio {
Score readProject(const juce::File& file);
juce::var projectJson(const Score& score);
void writeProject(const juce::File& file, const Score& score);
Score readMidi(const juce::File& file);
void writeMidi(const juce::File& file, const Score& score);
}
