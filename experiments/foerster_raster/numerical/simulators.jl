using Gen, Random
import JSON

function adoption(prior, shift)
    n = length(prior)
    next = similar(prior)
    total = 0.0
    @inbounds for i in 1:n
        left = prior[i == 1 ? n : i-1]
        right = prior[i == n ? 1 : i+1]
        utility = sin(7.17 * (i-1)) + shift + 0.4 * (left + right) + 0.3 * prior[i]
        next[i] = utility > 0 ? 1.0 : -1.0
        total += next[i]
    end
    next, total/n
end

function evolve(x, u)
    for _ in 1:2048
        x += (u - x - 0.25 * tanh(x))/2048
    end
    x
end

@gen function simulator(agents::Bool, n::Int)
    prev = false
    active = 0
    residents = agents ? zeros(8192) : Float64[]
    x = 0.0
    forecast = Float64[]
    for i in 1:n
        p = agents ? 0.45 : i == 1 ? 0.5 : prev ? 0.65 : 0.35
        on = @trace(bernoulli(p), (:switch, i))
        if agents
            shift = 0.0
            if on
                direction = @trace(bernoulli(0.5), (:direction, i))
                shift = direction ? 0.8 : -0.8
            end
            residents, x = adoption(residents, shift)
        else
            x = evolve(x, on ? 1.0 : -1.0)
        end
        push!(forecast, x)
        prev = on
        active += on
    end
    return (forecast, active)
end

shifted(path, b) = path[1] .+ b
# The static caller retains the unchanged simulation on bias-only updates.
@gen (static) function calibration(agents::Bool, n::Int)
    path ~ simulator(agents, n)
    bias ~ normal(0.0, 1.0)
    y ~ broadcasted_normal(shifted(path, bias), 1.0)
    return path
end

function chain(agents, y, n, seed, move)
    Random.seed!(seed)
    args = (agents, length(y))
    diffs = (NoChange(), NoChange())
    tr, _ = generate(calibration, args, choicemap((:y, y)))
    draws = Vector{Tuple{Int,Float64}}()
    for i in 1:n
        if move == "gibbs"
            forecast, _ = get_retval(tr)
            # Exact Gibbs is available for this particular calibration model.
            b = (sum(y) - sum(forecast))/(1+length(y)) + randn()/sqrt(1+length(y))
            tr, _, _, _ = update(tr, args, diffs, choicemap((:bias, b)))
        else
            tr, _ = mh(tr, select(:bias))
        end
        tr, _ = mh(tr, select(:path))
        if i > n ÷ 4
            push!(draws, (get_retval(tr)[2], tr[:bias]))
        end
    end
    draws
end

function ensemble(agents, y, n, seed, move)
    chains = Vector{Vector{Tuple{Int,Float64}}}(undef, 4)
    Threads.@threads for j in 1:4
        chains[j] = chain(agents, y, n, seed*10+j, move)
    end
    chains
end

function main(dir, n, reps, move)
    @assert move in ("gibbs", "prior")
    mkpath(dir)
    for (name, y) in [("agents", [0.4,-0.1,0.5,0.2]), ("state", [-0.2,0.3,0.8,0.5,-0.2,-0.5])]
        agents = name == "agents"
        ensemble(agents, y, 200, 41, move)
        for seed in 42:(41+reps)
            seconds = @elapsed chains = ensemble(agents, y, n, seed, move)
            println(name, " ", seed, " ", seconds)
            open(joinpath(dir, "gen-$name-$move-$seed.json"), "w") do f
                JSON.print(f, (;system="gen", case=name, move, seed, seconds, chains, workers=Threads.nthreads()))
            end
        end
    end
end
main(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), get(ARGS, 4, "gibbs"))
