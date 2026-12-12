function report = Plot_Theta0_RMS_Peak(mode, plotMode, profile, visibility, windowSize)
%PLOT_THETA0_RMS_PEAK Plot the RMS and peak errors from saved Simulink data.
%   Plot_Theta0_RMS_Peak() opens both figures for all four optimizers.
%   Plot_Theta0_RMS_Peak(3, 8, 'local') shows the AdamW peak errors only.
%   mode: 0 all, 1 SGD, 2 Adam, 3 AdamW, 4 SAM.
%   plotMode: 7 RMS, 8 peak, [7 8] both.
%   profile: 'paper' (default) or 'local'. visibility: 'on' or 'off'.
%   windowSize: [width height] in pixels, or [] for MATLAB's default.
%   report.Statistics contains the plotted values for each current channel.

if nargin < 1 || isempty(mode), mode = 0; end
if nargin < 2 || isempty(plotMode), plotMode = [7 8]; end
if nargin < 3 || isempty(profile), profile = 'paper'; end
if nargin < 4 || isempty(visibility), visibility = 'on'; end
if nargin < 5, windowSize = [780 460]; end
validateattributes(mode, {'numeric'}, {'scalar','real','integer','>=',0,'<=',4});
validateattributes(plotMode, {'numeric'}, {'vector','real','integer','>=',7,'<=',8});
plotMode = unique(plotMode(:).', 'stable');
profile = validatestring(profile, {'paper','local'});
visibility = validatestring(visibility, {'on','off'});
if ~isempty(windowSize)
    validateattributes(windowSize, {'numeric'}, {'vector','real','numel',2,'integer','positive','finite'});
end

optimizers = ["SGD", "Adam", "AdamW", "SAM"];
selected = mode;
if mode == 0
    selected = 1:4;
end
names = optimizers(selected);

suffix = "";
if strcmp(profile, 'local')
    suffix = "_local";
end
resultDir = fullfile(fileparts(mfilename('fullpath')), 'D_Inference', 'D2_Theta0_Validation', "simulink" + suffix);
dataFile = fullfile(resultDir, "theta0_simulink_all" + suffix + ".mat");
if ~isfile(dataFile) && mode ~= 0
    dataFile = fullfile(resultDir, "theta0_simulink_" + lower(names) + suffix + ".mat");
end
if ~isfile(dataFile)
    error('Theta0:MissingSimulinkData', 'Saved Simulink results not found: %s', dataFile);
end
d = load(dataFile, 'theta_deg', 'optimizer_names', 'trace_reference_a', ...
    'trace_lut_prediction_a', 'trace_lut_in_domain', 'trace_error_base_a', 'seeds');
if d.theta_deg ~= 0 || ~isequal(string(d.optimizer_names(:)).', optimizers)
    error('Theta0:UnexpectedDataset', 'Expected theta=0 results in SGD, Adam, AdamW, SAM order.');
end

valid = logical(d.trace_lut_in_domain(:));
if ~any(valid)
    error('Theta0:NoValidSamples', 'There are no trajectory samples inside the LUT domain.');
end
amplitudes = double(d.trace_error_base_a(:).');
reference = double(d.trace_reference_a(valid,:));
restored = double(d.trace_lut_prediction_a(valid,:,:,selected));
errorPct = 100 * (reference - restored) ./ amplitudes;
if ~all(isfinite(errorPct), 'all')
    error('Theta0:InvalidSamples', 'A selected optimizer has nonfinite errors at valid samples.');
end

% Average the RMS values calculated separately for each seed. The peak is
% the largest absolute error across valid time samples and all seeds.
perSeedRms = sqrt(mean(errorPct.^2, 1));
rmsPct = reshape(mean(perSeedRms, 3), 4, []);
rmsSdPct = reshape(std(perSeedRms, 0, 3), 4, []);
peakPct = reshape(max(abs(errorPct), [], [1 3]), 4, []);
channels = ["i_ds"; "i_qs"; "i_dr"; "i_qr"];
labels = ["i_{ds}", "i_{qs}", "i_{dr}", "i_{qr}"];
optimizerColumn = reshape(repmat(names, 4, 1), [], 1);
stats = table(optimizerColumn, repmat(channels, numel(names), 1), ...
    repmat(amplitudes(:), numel(names), 1), rmsPct(:), rmsSdPct(:), peakPct(:), ...
    'VariableNames', {'Optimizer','Channel','Base_A','RMS_percent','RMS_SD_percent','Peak_percent'});

figures = gobjects(numel(plotMode), 1);
for k = 1:numel(plotMode)
    isRms = plotMode(k) == 7;
    if isRms
        titleText = 'Current reconstruction RMS error';
        description = 'Seed mean \pm SD';
        values = rmsPct;
    else
        titleText = 'Peak absolute current reconstruction error';
        description = 'Maximum across samples and seeds';
        values = peakPct;
    end
    fig = figure('Name',titleText,'NumberTitle','off','WindowStyle','normal', ...
        'Resize','on','Visible',visibility,'Units','pixels','Color','w');
    if ~isempty(windowSize)
        fig.Position(3:4) = double(windowSize(:).');
    end
    ax = axes('Parent',fig);
    hold(ax, 'on');
    grid(ax, 'on');
    bars = bar(ax, 1:4, values, 'grouped');
    if isRms
        for n = 1:numel(names)
            errorbar(ax, bars(n).XEndPoints, values(:,n), rmsSdPct(:,n), ...
                'k', 'LineStyle','none', 'CapSize',5, 'HandleVisibility','off');
        end
    end
    xticks(ax, 1:4);
    xticklabels(ax, labels);
    ylabel(ax, 'Error [% of current amplitude]');
    title(ax, titleText);
    subtitle(ax, sprintf('%s profile | %s | %d/%d time points', ...
        profile, description, nnz(valid), numel(valid)));
    legend(ax, bars, names, 'Location','southoutside', 'Orientation','horizontal');
    figures(k) = fig;
end
report = struct('Statistics',stats, 'Figures',figures, 'DataFile',dataFile, ...
    'Seeds',d.seeds(:).', 'ValidSamples',nnz(valid), 'TotalSamples',numel(valid));
end
