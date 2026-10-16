#pragma once
#include <juce_core/juce_core.h>
namespace studio {
// JUCE's const char* String constructor is for ASCII, not UTF-8 source literals.
inline juce::String uiText(const char* utf8) { return juce::String::fromUTF8(utf8); }
}
