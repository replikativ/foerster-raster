using Gen, Statistics

@gen function driven(u, y)
    a = @trace(normal(0, 1), :a)
    b = @trace(normal(0, 1), :b)
    p, v = 0.0, 0.5
    for i in eachindex(u)
        p, v = a*p + v, b*v + u[i]
        @trace(normal(p, 0.5), (:measurement, i))
    end
    nothing
end

function bench(n)
    u = [sin(0.05*i) for i in 0:n-1]
    y = [cos(0.02*i) for i in 0:n-1]
    obs = choicemap((:a, 0.78), (:b, 0.55))
    for i in eachindex(y)
        obs[(:measurement, i)] = y[i]
    end
    sel = select(:a, :b)
    function evaluate()
        t, _ = generate(driven, (u, y), obs)
        _, _, g = choice_gradients(t, sel, nothing)
        (get_score(t), g[:a], g[:b])
    end
    result = evaluate()
    for _ in 1:5
        evaluate()
    end
    batch() = foreach(_ -> evaluate(), 1:5)
    times = [(@elapsed batch()) * 2e5 for _ in 1:15]
    println(join(("gen", n, median(times), result...), ","))
end
for n in (32,512,4096)
    bench(n)
end
