module SyNOFConvergence

using Logging
using SymbolicRegression

mutable struct HistoryLogger <: SymbolicRegression.AbstractSRLogger
    path::String
    interval::Int
    last_written::Int
    snapshot::Any
end

SymbolicRegression.get_logger(::HistoryLogger) = NullLogger()

function write_snapshot!(logger::HistoryLogger)
    isnothing(logger.snapshot) && return nothing
    front, variable_names, options, completed = logger.snapshot
    completed == logger.last_written && return nothing
    open(logger.path, "a") do io
        for member in front
            isfinite(member.loss) || continue
            equation = SymbolicRegression.string_tree(
                member.tree, options; variable_names=variable_names, pretty=false
            )
            escaped = replace(equation, "\"" => "\"\"")
            complexity = SymbolicRegression.compute_complexity(member, options)
            println(io, completed / options.populations, ",", completed, ",",
                    complexity, ",", member.loss, ",\"", escaped, "\"")
        end
    end
    logger.last_written = completed
    return nothing
end

function SymbolicRegression.logging_callback!(
    logger::HistoryLogger; state, datasets, ropt, options
)
    completed = ropt.niterations * options.populations * length(datasets) -
                sum(state.cycles_remaining)
    length(datasets) == 1 || error("SyNOF block history expects one search output")
    # Runtime options can be serialized to workers. Keep only the candidate
    # front here, never the live search state (which contains running Tasks).
    front = SymbolicRegression.calculate_pareto_frontier(only(state.halls_of_fame))
    logger.snapshot = (front, only(datasets).variable_names, options, completed)
    if logger.last_written < 0 ||
       completed % (logger.interval * options.populations) == 0 ||
       all(iszero, state.cycles_remaining)
        write_snapshot!(logger)
    end
    return nothing
end

end
