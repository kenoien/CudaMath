#pragma once

#include "cudamath/engine.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace cudamath {

struct ExecResult {
    std::string output;
    bool requestExit{false};
    bool clearOutput{false};
    bool showElapsed{false};
    double elapsedMs{0};
    bool incomplete{false};
};

// Evaluate one submission. Locks the engine so two sessions cannot overlap
// CUDA work. A submission whose control-flow blocks are still open returns
// incomplete and prints nothing.
ExecResult execute(Engine& engine, Session& session, std::string_view input);

// True when function/if/for/while/test/tests blocks are still open.
bool submissionIsOpen(std::string_view input);

// Figure commands. The GUI calls the copy, save, and close entry points on
// the UI thread. makeFigure stays inside the evaluator.
Value copyPlotFigure(Session& session, const std::vector<Value>& args);
Value savePlotFigure(Session& session, const std::vector<Value>& args);
void closeFigure(Session& session, int id);

std::string helpText();
std::string helpDocument();
std::string statusMemory(const Session& session);
std::string statusTimer(const Session& session);
std::string statusWorkspace(const Session& session);

}  // namespace cudamath
