function reports = Run_Theta0_Simulink(mode, profile, visibility, plotSeed, plotMode, windowSize)
%RUN_THETA0_SIMULINK Simulate and plot theta=0 inverse-flux LUT verification.
%   Run_Theta0_Simulink(1) runs SGD. Modes 2, 3, and 4 select Adam,
%   AdamW, and SAM. Mode 0 or [] runs all four.
%   profile is 'paper' (default), 'local', or 'both'. Use 'off' for batch
%   export without figure windows. The default plot seed is 123.
%   plotMode selects standalone figures (see View_Theta0_Simulink). To
%   switch among already saved results without running Simulink, use View.
%   windowSize is the initial [width height] of each window in pixels.
%   The model uses native Simulink 4-D linear interpolation within each
%   occupied grid cell, followed by current scaling and sign restoration.
%   The forward FEA flux and the direct MLP benchmark are input data.

if nargin < 1 || isempty(mode), mode = 0; end
if nargin < 2 || isempty(profile), profile = 'paper'; end
if nargin < 3 || isempty(visibility), visibility = 'on'; end
if nargin < 4, plotSeed = []; end
if nargin < 5, plotMode = []; end
if nargin < 6, windowSize = []; end
validateattributes(mode, {'numeric'}, {'scalar','integer','>=',0,'<=',4});
if ~isempty(plotMode)
    validateattributes(plotMode, {'numeric'}, {'vector','integer','>=',0,'<=',8});
end
if ~isempty(windowSize)
    validateattributes(windowSize, {'numeric'}, {'real','vector','numel',2,'integer','positive','finite'}, ...
        mfilename, 'windowSize');
end
profile = validatestring(profile, {'paper','local','both'});
visibility = validatestring(visibility, {'on','off'});
if mode == 0
    modes = 1:4;
else
    modes = mode;
end

root = fileparts(mfilename('fullpath'));
dataDir = fullfile(root, 'D_Inference', 'D2_Theta0_Validation');
inputFile = fullfile(dataDir, 'theta0_simulink_inputs.mat');
if ~isfile(inputFile)
    error('Theta0:MissingSimulinkInputs', ...
        'Run D_Inference/Export_Theta0_Simulink_Inputs.py to generate %s.', inputFile);
end
inputs = load(inputFile);
paper = load(fullfile(dataDir, 'theta0_validation.mat'));
local = load(fullfile(dataDir, 'theta0_validation_local.mat'));
checkInputAlignment(inputs, paper, local);
if ~isempty(plotSeed)
    validateattributes(plotSeed, {'numeric'}, {'scalar','integer'});
    if ~ismember(plotSeed, inputs.seeds)
        error('Theta0:MissingSeed', 'Plot seed %d is absent from the checkpoint data.', plotSeed);
    end
end

totalRows = sum(inputs.row_counts);
seedCount = numel(inputs.seeds);
predictions = nan(totalRows, 4, seedCount, 4, 'single');
validRows = inputs.lookup_row(:);
cellCount = size(inputs.lookup_table, 5);
gain = diag(double(inputs.current_std(:))) * double(inputs.current_inverse_whitening);

% Simulink processes a stream of independent samples. Keep placeholder rows
% at FEA gaps to preserve the time alignment of the exported trajectories.
% The fifth coordinate selects an occupied cell on an integer breakpoint.
% Its first four coordinates are the local interpolation fractions.
sampleTime = 1e-4;
t = (0:totalRows-1)' * sampleTime;
stream = repmat([0 0 0 0 1 1 1 1 1], totalRows, 1);
stream(validRows,:) = [double(inputs.lookup_query), double(inputs.restore_signs)];
[~, token] = fileparts(tempname);
model = ['theta0_inverse_' token];
if ~license('test', 'Simulink')
    error('Theta0:NoSimulinkLicense', 'Running the verification requires Simulink.');
end
load_system('simulink');
new_system(model, 'Model');
modelCleanup = onCleanup(@() close_system(model, 0));
buildModel(model, sampleTime, t(end));
work = get_param(model, 'ModelWorkspace');
assignin(work, 'lookupStream', timeseries(stream, t));
assignin(work, 'cellCount', cellCount);
assignin(work, 'currentGain', gain);
assignin(work, 'currentMean', double(inputs.current_mean(:)));

for k = modes
    for s = 1:seedCount
        for channel = 1:4
            table = inputs.lookup_table(:,:,:,:,:,channel,s,k);
            assignin(work, sprintf('currentTable%d', channel), double(table));
        end
        result = sim(model);
        restored = result.get('restored_currents');
        values = reshape(restored.Data, totalRows, 4);
        if numel(restored.Time) ~= totalRows || any(abs(restored.Time(:) - t) > 1e-10) || ...
                any(~isfinite(values(validRows,:)), 'all')
            error('Theta0:SimulinkOutput', 'Simulink returned unexpected sample times or values.');
        end
        predictions(validRows,:,s,k) = single(values(validRows,:));
        fprintf('Simulink completed %s, seed %d (%d valid queries).\n', ...
            char(string(inputs.optimizer_names{k})), inputs.seeds(s), numel(validRows));
    end
end
clear modelCleanup;

reports = struct();
counts = double(inputs.row_counts(:).');
test = predictions(1:counts(1),:,:,:);
if strcmp(profile,'paper') || strcmp(profile,'both')
    paperRows = counts(1) + (1:counts(2));
    reports.Paper = exportResults(paper, test, predictions(paperRows,:,:,:), modes, mode, ...
        dataDir, 'paper', visibility, plotSeed, plotMode, windowSize);
end
if strcmp(profile,'local') || strcmp(profile,'both')
    localRows = sum(counts(1:2)) + (1:counts(3));
    reports.Local = exportResults(local, test, predictions(localRows,:,:,:), modes, mode, ...
        dataDir, 'local', visibility, plotSeed, plotMode, windowSize);
end
end


function buildModel(model, sampleTime, stopTime)
step = sprintf('%.17g', sampleTime);
set_param(model, 'SolverType','Fixed-step', 'Solver','FixedStepDiscrete', ...
    'FixedStep',step, 'StopTime',sprintf('%.17g', stopTime), ...
    'ReturnWorkspaceOutputs','on');
from = [model '/Flux cell and signs'];
add_block('simulink/Sources/From Workspace', from, ...
    'VariableName','lookupStream', 'SampleTime',step, 'Interpolate','off', ...
    'OutputAfterFinalValue','Holding final value', 'Position',[35 147 142 183]);
add_block('simulink/Signal Routing/Demux', [model '/Coordinates'], ...
    'Outputs','[1 1 1 1 1 4]', 'Position',[184 55 189 278]);
add_line(model, 'Flux cell and signs/1', 'Coordinates/1');
add_block('simulink/Signal Routing/Mux', [model '/Whitened currents'], ...
    'Inputs','4', 'Position',[526 62 531 273]);
for channel = 1:4
    name = sprintf('Inverse LUT channel %d', channel);
    top = 35 + (channel - 1) * 77;
    path = [model '/' name];
    add_block('simulink/Lookup Tables/n-D Lookup Table', path, ...
        'NumberOfTableDimensions','5', 'Position',[300 top 450 top+59]);
    set_param(path, 'Table',sprintf('currentTable%d',channel), 'InterpMethod','Linear point-slope', ...
        'ExtrapMethod','Clip', 'BreakpointsForDimension1','[0 1]', ...
        'BreakpointsForDimension2','[0 1]', 'BreakpointsForDimension3','[0 1]', ...
        'BreakpointsForDimension4','[0 1]', 'BreakpointsForDimension5','1:cellCount');
    for input = 1:5
        add_line(model, sprintf('Coordinates/%d',input), sprintf('%s/%d',name,input), 'autorouting','on');
    end
    add_line(model, [name '/1'], sprintf('Whitened currents/%d',channel), 'autorouting','on');
end
add_block('simulink/Math Operations/Gain', [model '/Inverse whitening and scale'], ...
    'Gain','currentGain', 'Multiplication','Matrix(K*u) (u vector)', 'Position',[588 137 658 183]);
add_block('simulink/Math Operations/Bias', [model '/Restore mean'], ...
    'Bias','currentMean', 'Position',[707 146 760 174]);
add_block('simulink/Math Operations/Product', [model '/Restore dq signs'], ...
    'Inputs','**', 'Multiplication','Element-wise(.*)', 'Position',[805 148 835 182]);
add_block('simulink/Sinks/To Workspace', [model '/Log restored currents'], ...
    'VariableName','restored_currents', 'SaveFormat','Timeseries', 'Position',[881 144 993 184]);
add_line(model, 'Whitened currents/1', 'Inverse whitening and scale/1', 'autorouting','on');
add_line(model, 'Inverse whitening and scale/1', 'Restore mean/1');
add_line(model, 'Restore mean/1', 'Restore dq signs/1');
add_line(model, 'Coordinates/6', 'Restore dq signs/2', 'autorouting','on');
add_line(model, 'Restore dq signs/1', 'Log restored currents/1');
end


function checkInputAlignment(inputs, paper, local)
counts = [size(paper.test_reference_a,1), numel(paper.trace_time_s), numel(local.trace_time_s)];
mask = [paper.test_lut_in_domain(:); paper.trace_lut_in_domain(:); local.trace_lut_in_domain(:)];
names = string(inputs.optimizer_names(:));
if ~isequal(double(inputs.row_counts(:).'), counts) || inputs.theta_deg ~= 0 || ...
        ~isequal(double(inputs.lookup_row(:)), find(mask)) || ...
        ~isequal(inputs.test_index_matlab(:), paper.test_index_matlab(:)) || ...
        ~isequal(double(inputs.seeds(:)), double(paper.seeds(:))) || ...
        ~isequal(double(inputs.seeds(:)), double(local.seeds(:))) || ...
        ~isequal(names, string(paper.optimizer_names(:)), string(local.optimizer_names(:))) || ...
        inputs.lut_grid_size ~= paper.lut_grid_size || inputs.lut_grid_size ~= local.lut_grid_size
    error('Theta0:InputMismatch', 'Simulink inputs and reference MAT files have incompatible rows or checkpoints.');
end
end


function report = exportResults(reference, test, trace, modes, mode, dataDir, profile, visibility, plotSeed, plotMode, windowSize)
old = [reference.test_lut_prediction_a(:,:,:,modes); reference.trace_lut_prediction_a(:,:,:,modes)];
observed = [test(:,:,:,modes); trace(:,:,:,modes)];
if ~isequal(isfinite(old), isfinite(observed))
    error('Theta0:MaskMismatch', 'Simulink and reference LUT coverage differ.');
end
maxDelta = max(abs(double(old(isfinite(old))) - double(observed(isfinite(observed)))));
if maxDelta > 1e-3
    error('Theta0:NumericalMismatch', 'Simulink differs from the reference LUT by %.6g A.', maxDelta);
end

reference.test_lut_prediction_a = test;
reference.trace_lut_prediction_a = trace;
reference.verification_source = 'Simulink';
reference.simulink_lut_agreement_max_a = maxDelta;
if mode == 0
    fileTag = 'all';
else
    fileTag = lower(char(string(reference.optimizer_names{mode})));
end
if strcmp(profile,'local')
    outputDir = fullfile(dataDir, 'simulink_local');
    fileTag = [fileTag '_local'];
else
    outputDir = fullfile(dataDir, 'simulink');
end
if ~isfolder(outputDir), mkdir(outputDir); end
dataFile = fullfile(outputDir, ['theta0_simulink_' fileTag '.mat']);
save(dataFile, '-struct', 'reference', '-v7');
fprintf('%s profile: largest difference from the independently computed LUT %.6g A.\n', profile, maxDelta);
report = Validate_Theta0_Optimizers(mode, dataFile, outputDir, visibility, plotSeed, plotMode, windowSize);
report.LUTAgreementMaxA = maxDelta;
end
