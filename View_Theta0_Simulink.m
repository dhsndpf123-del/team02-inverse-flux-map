function report = View_Theta0_Simulink(mode, plotMode, profile, visibility, plotSeed, windowSize)
%VIEW_THETA0_SIMULINK Plot saved Simulink results without rerunning Simulink.
%   View_Theta0_Simulink(2, 4) shows only Adam's reconstruction error.
%   mode: 1 SGD, 2 Adam, 3 AdamW, 4 SAM, 0 all optimizers.
%   plotMode: 1 stator current, 2 rotor current, 3 stator d-axis detail,
%   4 reconstruction error, 5 FEA flux, 6 holdout, 7 RMS error, 8 peak error.
%   Use [7 8] for the two error summaries. 0 shows plots 1 to 4.
%   profile: 'paper' (default) or 'local'. visibility: 'on' or 'off'.
%   plotSeed selects a recorded seed; the default is the first seed.
%   windowSize is the initial [width height] in pixels (default [400 200]).
%   Use [] for MATLAB's default size, or resize by dragging a window edge.

if nargin < 1 || isempty(mode), mode = 3; end
if nargin < 2, plotMode = []; end
if nargin < 3 || isempty(profile), profile = 'paper'; end
if nargin < 4, visibility = []; end
if nargin < 5, plotSeed = []; end
if nargin < 6, windowSize = [400 200]; end
validateattributes(mode, {'numeric'}, {'scalar','integer','>=',0,'<=',4});
profile = validatestring(profile, {'paper','local'});

root = fileparts(mfilename('fullpath'));
outputName = 'simulink';
suffix = '';
if strcmp(profile, 'local')
    suffix = '_local';
    outputName = [outputName suffix];
end
outputDir = fullfile(root, 'D_Inference', 'D2_Theta0_Validation', outputName);
dataFile = fullfile(outputDir, ['theta0_simulink_all' suffix '.mat']);
if ~isfile(dataFile) && mode ~= 0
    optimizers = {'sgd','adam','adamw','sam'};
    dataFile = fullfile(outputDir, ['theta0_simulink_' optimizers{mode} suffix '.mat']);
end
if ~isfile(dataFile)
    error('Theta0:MissingSimulinkResults', ...
        'No saved results for this selection. Run Run_Theta0_Simulink(%d, ''%s'', ''off'') first.', mode, profile);
end
report = Validate_Theta0_Optimizers(mode, dataFile, outputDir, visibility, plotSeed, plotMode, windowSize);
end
