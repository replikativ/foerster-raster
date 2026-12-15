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

function chain(model, d, y, eps, steps, seed, burn, n)
    Random.seed!(seed)
    trace, _ = generate(model, (), choicemap(:reading => y))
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

open("target/geometry/gen.tsv", "w") do out
    println(out, "model\tmethod\tseed\tbuild\tseconds\tcalls\tdraws")
    for (name, model, d, y, eps, steps) in (("hierarchy", hierarchy, 5, 1.0, 0.18, 9),
                                           ("shell", shell, 8, 8.0, 0.17, 8))
        warm = @elapsed chain(model, d, y, eps, steps, 56, 100, 300)
        for seed in 1401:1404
            seconds = @elapsed draws = chain(model, d, y, eps, steps, seed, 300, 2000)
            println(out, join((name, "hmc", seed, warm, seconds, 0, join(vec(draws), ",")), "\t"))
            flush(out)
        end
    end
end
