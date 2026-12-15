using Gen, Random

@gen function hierarchy()
    m = @trace(normal(0.0, 1.0), 1)
    s = 0.0
    for j in 2:5
        s += @trace(normal(m, 0.35), j)
    end
    @trace(normal(s/4, 0.7), :reading)
end

@gen function shell()
    s = 0.0
    for j in 1:8
        x = @trace(normal(0.0, 1.0), j)
        s += x*x
    end
    @trace(normal(s, 2.0), :reading)
end

@gen function logistic(n::Int)
    u = @trace(normal(0.0, 1.0), 1)
    v = @trace(normal(0.0, 1.0), 2)
    for j in 0:n-1
        eta = u + v*(0.125*mod(j,17)-1.0)
        @trace(bernoulli(1/(1+exp(-eta))), (:y, j))
    end
end

@gen function robust()
    x = @trace(normal(0.0, 1.0), 1)
    for j in 1:7
        @trace(cauchy(x, 0.75), (:y, j))
    end
end

function chain(model, d, args, obs, eps, steps, seed, burn, n)
    Random.seed!(seed)
    trace, _ = generate(model, args, obs)
    selection = select((1:d)...)
    draws = Matrix{Float64}(undef, d, n)
    for i in 1:(burn+n)
        trace, _ = Gen.hmc(trace, selection; L=steps, eps=eps)
        if i > burn
            for j in 1:d
                draws[j, i-burn] = trace[j]
            end
        end
    end
    draws
end

function cases(extended)
    common = Any[("hierarchy", hierarchy, 5, (), choicemap(:reading => 1.0), 0.18, 9),
                 ("shell", shell, 8, (), choicemap(:reading => 8.0), 0.17, 8)]
    if extended
        obs = choicemap()
        for (i, y) in enumerate([-0.4, 0.0, 0.4, 0.55, 0.65, 1.1, 9.0])
            obs[(:y, i)] = y
        end
        push!(common, ("robust", robust, 1, (), obs, 0.15, 6))
        for (n, h) in [(32, 0.13), (512, 0.035)]
            data = choicemap()
            for j in 0:n-1
                data[(:y, j)] = mod(j*37,101) < 25+3*mod(j,17)
            end
            push!(common, ("logistic$n", logistic, 2, (n,), data, h, 6))
        end
    end
    common
end

followup = ARGS == ["followup"]
extended = followup || ARGS == ["extended"]
burn, n, seeds = followup ? (800, 8000, 1501:1504) : (300, 2000, 1401:1404)
open(followup ? "target/cost/gen-long.tsv" : extended ? "target/cost/gen.tsv" : "target/geometry/gen.tsv", "w") do out
    println(out, "model\tmethod\tseed\tbuild\tseconds\tcalls\tdraws")
    for (name, model, d, args, obs, eps, steps) in cases(extended)
        followup && name != "robust" && continue
        for len in (followup ? [6,3] : [steps])
            warm = @elapsed chain(model, d, args, obs, eps, len, 56, 100, 300)
            for seed in seeds
                seconds = @elapsed draws = chain(model, d, args, obs, eps, len, seed, burn, n)
                println(out, join((name, followup ? "hmc$len" : "hmc", seed, warm, seconds, 0, join(vec(draws), ",")), "\t"))
                flush(out)
            end
        end
    end
end
