function seconds = benchmarkRolling(x,w)
% Run with the same x and w used for the Python benchmark.
f = @() movmean(x,[w-1 0]);
seconds = timeit(f);
end
