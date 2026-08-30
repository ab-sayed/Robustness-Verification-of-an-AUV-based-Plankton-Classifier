% =========================================================================
% File: run_copepod_verification_relu.m
%
% Purpose:
%   Run robustness verification on the ReLU-activated clean neural ODE
%   plankton classifier.
%
% Description:
%   Thin wrapper that selects the ReLU weights / test-image pair and calls
%   run_copepod_verification. All the work happens there; this file exists so
%   the model being verified is obvious from the filename.
%
% Prerequisites:
%   - NNV 2.0
%   - TNODEV toolbox on the MATLAB path
%
% Outputs:
%   Same as run_copepod_verification: console diagnostic, per-image verdicts
%   and a final robust / unknown / not-robust summary.
%
% Part of the TNODEV Toolbox
% Tool LINK: https://zenodo.org/records/20546366
% Tool Paper: "TNODEV: Toolbox for Neural ODE Verification"
%
% Author:
%   Abdelrahman Sayed Sayed   <abdelrahman.ibrahim -AT- univ-eiffel.fr>
%
% License: CC BY-NC-SA 4.0
% =========================================================================

% ------------- BEGIN CODE --------------

function run_copepod_verification_relu()

run_copepod_verification('odenet_relu_clean_weights.mat', ...
                         'copepod_test_images_relu_clean.mat');

end

% ------------- END CODE --------------
