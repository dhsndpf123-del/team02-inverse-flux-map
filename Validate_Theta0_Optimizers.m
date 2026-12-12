function report = Validate_Theta0_Optimizers(mode, dataFile, outputDir, visibility, plotSeed, plotMode, windowSize)
%VALIDATE_THETA0_OPTIMIZERS Verify the fixed-angle inverse flux map in MATLAB.
%   Validate_Theta0_Optimizers(1) plots SGD. Modes 2, 3, and 4 plot Adam,
%   AdamW, and SAM (Adam). Omit mode or use 0 to compare all four.
%   report = Validate_Theta0_Optimizers(mode, dataFile, outputDir, ...
%       visibility, plotSeed, plotMode, windowSize) returns figures and error tables.
%   Pass [] to keep a default. Set visibility to 'off' for batch export.
%   The default plot seed is the first exported seed (123 in the run).
%   Error tables always use every exported seed.
%   Pass the theta0_validation_local.mat path as dataFile to use the
%   alternate operating trajectory shipped with the Simulink example.
%   Simulink exports identify the LUT result through verification_source.
%   plotMode selects standalone figures: 1 stator current, 2 rotor current,
%   3 stator d-axis detail, 4 reconstruction error, 5 FEA flux, 6 holdout,
%   7 trajectory RMS error, 8 trajectory peak error. Use 0 for plots 1 to 4.
%   windowSize is the initial [width height] in pixels (optional).

if nargin < 1 || isempty(mode)
    mode = 0;
end
validateattributes(mode, {'numeric'}, {'scalar','integer','>=',0,'<=',4});
if mode == 0
    modes = 1:4;
else
    modes = mode;
end
rootDir = fileparts(mfilename('fullpath'));
if nargin < 2 || isempty(dataFile)
    dataFile = fullfile(rootDir, 'D_Inference', 'D2_Theta0_Validation', 'theta0_validation.mat');
end
if nargin < 4 || isempty(visibility)
    visibility = 'on';
end
visibility = validatestring(visibility, {'on','off'});
if nargin < 7
    windowSize = [];
end
if ~isempty(windowSize)
    validateattributes(windowSize, {'numeric'}, {'real','vector','numel',2,'integer','positive','finite'}, ...
        mfilename, 'windowSize');
    windowSize = double(windowSize(:).');
end
figureSettings = struct('Visibility', visibility, 'Size', windowSize);
if nargin < 6 || isempty(plotMode)
    plotMode = 0;
end
validateattributes(plotMode, {'numeric'}, {'vector','integer','>=',0,'<=',8});
plotMode = unique(plotMode(:).', 'stable');
if ismember(0, plotMode)
    plotMode = [1:4, plotMode(plotMode > 4)];
end
if ~isfile(dataFile)
    error('Theta0:MissingData', 'Missing %s. Run the theta-zero export in D_Inference first.', dataFile);
end

d = load(dataFile);
validateData(d, modes);
source = "";
if isfield(d, 'verification_source')
    mustBeTextScalar(d.verification_source);
    source = strip(string(d.verification_source));
end
if nargin < 3 || isempty(outputDir)
    [dataDir, dataName] = fileparts(dataFile);
    outputName = 'matlab';
    if strcmpi(source, 'Simulink')
        outputName = 'simulink';
    end
    if endsWith(dataName, '_local')
        outputName = [outputName '_local'];
    end
    [~, directoryName] = fileparts(dataDir);
    if strcmpi(directoryName, outputName)
        outputDir = dataDir;
    else
        outputDir = fullfile(dataDir, outputName);
    end
end
seeds = d.seeds(:).';
if nargin < 5 || isempty(plotSeed)
    plotSeed = seeds(1);
end
validateattributes(plotSeed, {'numeric'}, {'scalar','integer'});
seedIndex = find(seeds == plotSeed, 1);
if isempty(seedIndex)
    error('Theta0:MissingSeed', 'Seed %d is absent. Available seeds: %s.', plotSeed, mat2str(seeds));
end
if ~isfolder(outputDir)
    mkdir(outputDir);
end

optimizerNames = reshape(string(d.optimizer_names), 1, []);
channels = ["i_ds", "i_qs", "i_dr", "i_qr"];
channelLabels = ["i_{ds}", "i_{qs}", "i_{dr}", "i_{qr}"];
baseA = double(d.current_base_a(:).');
traceBaseA = double(d.trace_error_base_a(:).');
testMask = logical(d.test_lut_in_domain(:));
traceFeaMask = logical(d.trace_fea_valid(:));
traceMask = logical(d.trace_lut_in_domain(:));
if mode == 0
    fileTag = 'all';
else
    fileTag = char(lower(regexprep(optimizerNames(mode), '\s+.*', '')));
end

% Match sample support for the direct-vs-LUT rows. The full holdout is
% retained as a separate direct-inference row for continuity with training.
testAll = true(size(testMask));
parts = cell(numel(modes) * numel(seeds), 1);
part = 0;
for k = modes
    for s = 1:numel(seeds)
        name = optimizerNames(k);
        seed = seeds(s);
        testDirect = d.test_prediction_a(:,:,s,k);
        traceDirect = d.trace_prediction_a(:,:,s,k);
        part = part + 1;
        parts{part} = [ ...
            measure(name, seed, "Test full", "Direct MLP", d.test_reference_a, testDirect, testAll, channels, baseA); ...
            measure(name, seed, "Test in LUT domain", "Direct MLP", d.test_reference_a, testDirect, testMask, channels, baseA); ...
            measure(name, seed, "Test in LUT domain", "Interpolated LUT", d.test_reference_a, d.test_lut_prediction_a(:,:,s,k), testMask, channels, baseA); ...
            measure(name, seed, "Trajectory in FEA domain", "Direct MLP", d.trace_reference_a, traceDirect, traceFeaMask, channels, traceBaseA); ...
            measure(name, seed, "Trajectory in LUT domain", "Direct MLP", d.trace_reference_a, traceDirect, traceMask, channels, traceBaseA); ...
            measure(name, seed, "Trajectory in LUT domain", "Interpolated LUT", d.trace_reference_a, d.trace_lut_prediction_a(:,:,s,k), traceMask, channels, traceBaseA)];
    end
end
metrics = vertcat(parts{:});
summary = groupsummary(metrics, {'Optimizer','Dataset','Inference','Channel','Samples', ...
    'AvailableSamples','Base_A'}, {'mean','std'}, ...
    {'MAE_A','RMSE_A','MaxAbs_A','MAE_percent_base','RMSE_percent_base','MaxAbs_percent_base'});
summary = renamevars(summary, 'GroupCount', 'Seeds');

[figures, figureFiles] = exportPlots(d, metrics, summary, modes, plotMode, seedIndex, ...
    optimizerNames, baseA, traceBaseA, channels, channelLabels, figureSettings, source, outputDir, fileTag);

metricsFile = fullfile(outputDir, sprintf('theta0_metrics_%s_by_seed.csv', fileTag));
summaryFile = fullfile(outputDir, sprintf('theta0_metrics_%s_summary.csv', fileTag));
writetable(metrics, metricsFile);
writetable(summary, summaryFile);

fprintf('\nTheta 0 deg inverse flux map | plot seed %d\n', plotSeed);
if strlength(source) > 0
    fprintf('LUT result source: %s\n', source);
end
fprintf('LUT support: test %d/%d, trajectory %d/%d points. Trajectory FEA support: %d/%d.\n', ...
    nnz(testMask), numel(testMask), nnz(traceMask), numel(traceMask), nnz(traceFeaMask), numel(traceMask));
fprintf('Per-seed metrics: %s\nAcross-seed summary: %s\n', metricsFile, summaryFile);
report = struct('Metrics', metrics, 'Summary', summary, 'Figures', figures, ...
    'FigureFiles', figureFiles, 'MetricsFile', metricsFile, 'SummaryFile', summaryFile, ...
    'PlotSeed', plotSeed, 'DataFile', dataFile, 'VerificationSource', source);
end


function validateData(d, modes)
fields = {'theta_deg','optimizer_names','seeds','current_base_a','trace_error_base_a', ...
    'test_reference_a','test_prediction_a','test_lut_prediction_a','test_lut_in_domain', ...
    'trace_time_s','trace_reference_a','trace_prediction_a','trace_lut_prediction_a', ...
    'trace_lut_in_domain','trace_fea_valid','trace_flux_wb','trace_view_s','trace_zoom_s'};
for k = 1:numel(fields)
    if ~isfield(d, fields{k})
        error('Theta0:MissingField', 'The MAT file is missing %s.', fields{k});
    end
end
if ~isscalar(d.theta_deg) || d.theta_deg ~= 0
    error('Theta0:WrongAngle', 'Expected a fixed theta_r of 0 deg.');
end
names = reshape(string(d.optimizer_names), 1, []);
if numel(names) ~= 4 || ~isequal(names(1:3), ["SGD", "Adam", "AdamW"]) || ~startsWith(names(4), "SAM")
    error('Theta0:OptimizerOrder', 'Expected SGD, Adam, AdamW, and SAM in this order.');
end
validateattributes(d.seeds, {'numeric'}, {'vector','nonempty','integer','finite'});
if numel(unique(d.seeds)) ~= numel(d.seeds)
    error('Theta0:DuplicateSeed', 'Each seed must appear once in the MAT file.');
end
validateattributes(d.current_base_a, {'numeric'}, {'vector','numel',4,'positive','finite'});
validateattributes(d.trace_error_base_a, {'numeric'}, {'vector','numel',4,'positive','finite'});
validateattributes(d.trace_time_s, {'numeric'}, {'vector','finite','increasing','nonempty'});
validateattributes(d.trace_view_s, {'numeric'}, {'vector','numel',2,'finite','increasing'});
validateattributes(d.trace_zoom_s, {'numeric'}, {'vector','numel',2,'finite','increasing'});
testDirectMask = true(size(d.test_reference_a,1), 1);
checkArrays(d.test_reference_a, d.test_prediction_a, d.test_lut_prediction_a, ...
    testDirectMask, d.test_lut_in_domain, numel(d.seeds), modes);
checkArrays(d.trace_reference_a, d.trace_prediction_a, d.trace_lut_prediction_a, ...
    d.trace_fea_valid, d.trace_lut_in_domain, numel(d.seeds), modes);
validateattributes(d.trace_flux_wb, {'numeric'}, {'size',size(d.trace_reference_a)});
if ~all(isfinite(d.trace_flux_wb(logical(d.trace_fea_valid(:)),:)), 'all')
    error('Theta0:FluxValues', 'A supported forward FEA flux value is not finite.');
end
if numel(d.trace_time_s) ~= size(d.trace_reference_a, 1)
    error('Theta0:TimeLength', 'The trajectory time vector and current rows have different lengths.');
end
end


function checkArrays(reference, direct, lut, directMask, lutMask, seedCount, modes)
validateattributes(reference, {'numeric'}, {'2d','nonempty','ncols',4,'finite'});
validateattributes(directMask, {'numeric','logical'}, {'vector','numel',size(reference,1),'binary'});
validateattributes(lutMask, {'numeric','logical'}, {'vector','numel',size(reference,1),'binary'});
directMask = logical(directMask(:));
lutMask = logical(lutMask(:));
if any(lutMask & ~directMask)
    error('Theta0:PredictionSupport', 'LUT support must be a subset of direct inference support.');
end
expectedSize = [size(reference,1), 4, seedCount, 4];
if ~isequal(size(direct), expectedSize) || ~isequal(size(lut), expectedSize)
    error('Theta0:PredictionShape', 'Expected predictions with dimensions [samples x 4 x seeds x 4].');
end
if ~all(isfinite(direct(directMask,:,:,modes)), 'all') || ~all(isfinite(lut(lutMask,:,:,modes)), 'all')
    error('Theta0:PredictionValues', 'An in-domain prediction is not finite.');
end
end


function rows = measure(name, seed, dataset, inference, reference, prediction, mask, channels, baseA)
err = double(reference(mask,:)) - double(prediction(mask,:));
samples = nnz(mask);
if samples == 0
    absMax = nan(1,4);
else
    absMax = max(abs(err), [], 1);
end
mae = mean(abs(err), 1);
rmse = sqrt(mean(err.^2, 1));
rows = table(repmat(name, 4, 1), repmat(seed, 4, 1), repmat(dataset, 4, 1), ...
    repmat(inference, 4, 1), channels(:), repmat(samples, 4, 1), repmat(numel(mask), 4, 1), ...
    baseA(:), mae(:), rmse(:), absMax(:), 100*mae(:)./baseA(:), ...
    100*rmse(:)./baseA(:), 100*absMax(:)./baseA(:), 'VariableNames', ...
    {'Optimizer','Seed','Dataset','Inference','Channel','Samples','AvailableSamples', ...
     'Base_A','MAE_A','RMSE_A','MaxAbs_A','MAE_percent_base','RMSE_percent_base','MaxAbs_percent_base'});
end


function [figures, files] = exportPlots(d, metrics, summary, modes, plotMode, seed, names, baseA, errorBaseA, ...
    channels, labels, figureSettings, source, outputDir, fileTag)
trajectoryModes = plotMode(plotMode <= 4);
plotFluxes = ismember(5, plotMode);
plotHoldouts = ismember(6, plotMode);
errorModes = plotMode(plotMode >= 7);
count = numel(modes)*numel(trajectoryModes) + 2*plotFluxes + 4*plotHoldouts + numel(errorModes);
figures = gobjects(count, 1);
files = strings(count, 1);
plotKeys = ["stator", "rotor", "zoom", "error"];
part = 0;
for k = modes
    optimizer = lower(regexprep(names(k), '\s+.*', ''));
    for view = trajectoryModes
        part = part + 1;
        figures(part) = plotTrajectory(d, view, names(k), k, seed, baseA, errorBaseA, labels, figureSettings, source);
        stem = sprintf('theta0_%s_seed%d_%s', optimizer, d.seeds(seed), plotKeys(view));
        files(part) = saveFigure(figures(part), outputDir, stem);
    end
end
if plotFluxes
    for side = 1:2
        part = part + 1;
        figures(part) = plotFlux(d, side, figureSettings);
        files(part) = saveFigure(figures(part), outputDir, "theta0_forward_fea_flux_" + plotKeys(side));
    end
end
if plotHoldouts
    for c = 1:4
        part = part + 1;
        figures(part) = plotHoldout(summary, names(modes), channels(c), labels(c), figureSettings, source);
        tag = string(strjoin(lower(regexprep(names(modes), '\s+.*', '')), '_'));
        files(part) = saveFigure(figures(part), outputDir, "theta0_holdout_" + tag + "_" + channels(c));
    end
end
if ~isempty(errorModes)
    trajectory = metrics(metrics.Dataset == "Trajectory in LUT domain" & ...
        metrics.Inference == "Interpolated LUT", :);
    errorKeys = ["rms", "peak"];
    for view = errorModes
        part = part + 1;
        figures(part) = plotErrorStatistic(trajectory, view, names(modes), channels, labels, figureSettings);
        stem = "theta0_trajectory_" + errorKeys(view-6) + "_" + fileTag;
        files(part) = saveFigure(figures(part), outputDir, stem);
    end
end
end


function fig = plotTrajectory(d, view, optimizer, k, s, baseA, errorBaseA, labels, figureSettings, source)
plotNames = ["Stator currents", "Rotor currents", "Stator d-axis detail", "Reconstruction error"];
titleText = optimizer + " - " + plotNames(view);
[fig, ax] = newAxes(titleText, figureSettings);
colors = colororder(ax);
time = double(d.trace_time_s(:));
refA = double(d.trace_reference_a);
reconA = double(d.trace_lut_prediction_a(:,:,s,k));
lutMask = logical(d.trace_lut_in_domain(:));
reconA(~lutMask,:) = NaN;

if view == 3
    window = double(d.trace_zoom_s(:).');
else
    window = double(d.trace_view_s(:).');
end
inWindow = time >= window(1) & time <= window(2);
t = time(inWindow);
reference = refA(inWindow,:);
restored = reconA(inWindow,:);

if view == 4
    err = 100*(reference - restored) ./ errorBaseA;
    for c = 1:4
        plot(ax, t, err(:,c), 'Color',colors(c,:), 'LineWidth',1.2, 'DisplayName',labels(c));
    end
    yline(ax, 0, ':', 'HandleVisibility','off');
    peak = max(abs(err), [], 'all', 'omitnan');
    if isfinite(peak)
        titleText = sprintf('%s (peak %.2f%%)', titleText, peak);
    end
    ylabel(ax, '(Reference - restored) / amplitude [%]');
else
    switch view
        case 1
            pair = [1 2];
        case 2
            pair = [3 4];
        case 3
            pair = 1;
    end
    for c = pair
        plot(ax, t, reference(:,c)/baseA(c), '--', 'Color',colors(c,:), ...
            'LineWidth',1.1, 'DisplayName',labels(c) + " reference");
        plot(ax, t, restored(:,c)/baseA(c), 'Color',colors(c,:), ...
            'LineWidth',1.3, 'DisplayName',labels(c) + " restored");
    end
    ylabel(ax, sprintf('Current [p.u. of %.2f A]', baseA(pair(1))));
end
title(ax, titleText, 'Interpreter','none');
caption = sprintf('Seed %d, LUT support %d/%d', d.seeds(s), nnz(lutMask), numel(lutMask));
if strlength(source) > 0
    caption = sprintf('%s, %s', source, caption);
end
subtitle(ax, caption, 'Interpreter','none');
xlabel(ax, 'Time [s]');
xlim(ax, window);
legend(ax, 'Location','best');
end


function fig = plotHoldout(summary, names, channel, label, figureSettings, source)
titleText = "Held-out FEA comparison - " + label;
[fig, ax] = newAxes(titleText, figureSettings);
scope = summary.Dataset == "Test in LUT domain" & summary.Channel == channel;
paths = ["Direct MLP", "Interpolated LUT"];
means = nan(2,numel(names));
deviations = nan(2,numel(names));
for k = 1:numel(names)
    for p = 1:numel(paths)
        row = scope & summary.Optimizer == names(k) & summary.Inference == paths(p);
        means(p,k) = summary.mean_MAE_percent_base(row);
        deviations(p,k) = summary.std_MAE_percent_base(row);
    end
end
bars = bar(ax, 1:2, means, 'grouped');
for k = 1:numel(names)
    errorbar(ax, bars(k).XEndPoints, means(:,k), deviations(:,k), ...
        'k', 'LineStyle','none', 'CapSize',5, 'HandleVisibility','off');
end
if strlength(source) > 0
    paths(2) = source + " LUT";
end
xticks(ax, 1:2);
xticklabels(ax, paths);
ylabel(ax, 'MAE [% of base current]');
title(ax, titleText);
subtitle(ax, sprintf('%d/%d test samples, mean \\pm SD', ...
    unique(summary.Samples(scope)), unique(summary.AvailableSamples(scope))));
legend(ax, bars, names, 'Location','best');
end


function fig = plotErrorStatistic(trajectory, view, names, channels, labels, figureSettings)
isRms = view == 7;
if isRms
    titleText = 'Current reconstruction RMS error';
    definition = 'Mean across seeds \pm SD';
else
    titleText = 'Peak absolute current reconstruction error';
    definition = 'Maximum across samples and seeds';
end
[fig, ax] = newAxes(titleText, figureSettings);
values = nan(numel(channels), numel(names));
deviations = nan(size(values));
for k = 1:numel(names)
    for c = 1:numel(channels)
        rows = trajectory.Optimizer == names(k) & trajectory.Channel == channels(c);
        if isRms
            seedRms = trajectory.RMSE_percent_base(rows);
            values(c,k) = mean(seedRms, 'omitnan');
            deviations(c,k) = std(seedRms, 'omitnan');
        else
            values(c,k) = max(trajectory.MaxAbs_percent_base(rows), [], 'omitnan');
        end
    end
end
bars = bar(ax, 1:numel(channels), values, 'grouped');
if isRms
    for k = 1:numel(names)
        errorbar(ax, bars(k).XEndPoints, values(:,k), deviations(:,k), ...
            'k', 'LineStyle','none', 'CapSize',5, 'HandleVisibility','off');
    end
end
xticks(ax, 1:numel(channels));
xticklabels(ax, labels);
ylabel(ax, 'Error [% of current amplitude]');
title(ax, titleText);
subtitle(ax, sprintf('%s | %d/%d valid samples per seed', definition, ...
    trajectory.Samples(1), trajectory.AvailableSamples(1)));
legend(ax, bars, names, 'Location','southoutside', 'Orientation','horizontal');
end


function fig = plotFlux(d, side, figureSettings)
names = ["Stator flux linkage", "Rotor flux linkage"];
labels = ["\lambda_{ds}", "\lambda_{qs}", "\lambda_{dr}", "\lambda_{qr}"];
units = ["Wb-turn", "mWb-turn"];
scales = [1 1000];
[fig, ax] = newAxes(names(side), figureSettings);
time = double(d.trace_time_s(:));
window = double(d.trace_view_s(:).');
inWindow = time >= window(1) & time <= window(2);
feaMask = logical(d.trace_fea_valid(:));
flux = double(d.trace_flux_wb);
flux(~feaMask,:) = NaN;
pair = (2*side-1):(2*side);
for c = pair
    plot(ax, time(inWindow), scales(side)*flux(inWindow,c), 'LineWidth',1.2, 'DisplayName',labels(c));
end
title(ax, names(side));
subtitle(ax, sprintf('Forward FEA, valid %d/%d', nnz(feaMask), numel(feaMask)));
xlabel(ax, 'Time [s]');
ylabel(ax, "Flux linkage [" + units(side) + "]");
xlim(ax, window);
legend(ax, 'Location','best');
end


function [fig, ax] = newAxes(name, settings)
fig = figure('Name', name, 'NumberTitle','off', 'Visible',settings.Visibility, ...
    'Color','w', 'WindowStyle','normal', 'Resize','on', 'Units','pixels');
if ~isempty(settings.Size)
    fig.Position(3:4) = settings.Size;
end
ax = axes('Parent',fig);
hold(ax, 'on');
grid(ax, 'on');
end


function png = saveFigure(fig, dirName, name)
stem = string(fullfile(dirName, name));
png = stem + ".png";
exportgraphics(fig, png, 'Resolution',300);
exportgraphics(fig, stem + ".pdf", 'ContentType','vector');
end
