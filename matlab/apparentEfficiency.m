function eta = apparentEfficiency(noxIn,noxOut,minInlet)
% Apparent concentration-based conversion; not a regulatory mass rate.
eta = nan(size(noxIn));
ok = isfinite(noxIn) & isfinite(noxOut) & noxIn > minInlet & noxOut >= 0;
eta(ok) = 100 .* (noxIn(ok)-noxOut(ok))./noxIn(ok);
end
