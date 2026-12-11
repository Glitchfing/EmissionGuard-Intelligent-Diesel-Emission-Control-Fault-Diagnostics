function result = analyzeRun(T,minInlet)
% T is a table containing NOx_in_ppm and NOx_out_ppm.
result = table();
result.apparent_efficiency_pct = apparentEfficiency(T.nox_in_ppm,T.nox_out_ppm,minInlet);
if ismember('dpf_dp_kpa',T.Properties.VariableNames) && ismember('expected_dpf_dp_kpa',T.Properties.VariableNames)
    result.dpf_pressure_residual_kpa = pressureResidual(T.dpf_dp_kpa,T.expected_dpf_dp_kpa);
end
end
