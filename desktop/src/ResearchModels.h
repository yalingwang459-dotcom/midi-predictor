#pragma once
// Explicit inspection checkpoints, not quality-certified releases.
namespace studio {
inline bool verifiedResearchModel(const juce::var& m) {
    if(!static_cast<bool>(m["ready"]) || static_cast<int>(m["research_protocol"])!=1 || static_cast<int>(m["trained_steps"])!=2304) return false;
    const auto name=m["model"].toString(), hash=m["sha256"].toString();
    return (name=="research-control-17" && hash=="34eb61903f97f5663493eff07d06c18d06062602840909352721694fa6821c64") ||
           (name=="research-progress-17" && hash=="1f35c6c6e60da3098d43d35be0582e8944565f7bdda68a81f17842af0b5e2757") ||
           (name=="research-aba-17" && hash=="09223723d0db9759f706f0e49a5e73af056bfa08d8f8d9df7b9aca2e996f4e96") ||
           (name=="research-control-29" && hash=="1de056d2a7e458db7355d2bca4ae970937986a68cb2caf7a1f4a5f480a25f319") ||
           (name=="research-progress-29" && hash=="008b96fa6f770b914e1f3ed69334ec56596e0593995f084430b93e97a83c8f07") ||
           (name=="research-aba-29" && hash=="999e8c9922c936e760c89850620601c3f5168755a472ec0ced7b95feb4289e15");
}
inline const char* researchProfile(int id) {
    switch(id) {
        case 3: return "research-control-17";
        case 4: return "research-progress-17";
        case 5: return "research-aba-17";
        case 6: return "research-control-29";
        case 7: return "research-progress-29";
        case 8: return "research-aba-29";
        default: return "";
    }
}
}
