function [mu,sigma] = trailingStats(x,w)
% Causal trailing statistics; partial windows are included.
mu = movmean(x,[w-1 0],'omitnan');
sigma = movstd(x,[w-1 0],1,'omitnan');
end
