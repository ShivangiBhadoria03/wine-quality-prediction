%%% multivar_regression.m
%
% Function that performs multivariable linear regression using Gradient
% Descent
%
% Inputs:
%  x - Data matrix of points of size m x (n + 1)
%      Each row is a point and each column is a feature
%      The FIRST column is assumed to be 1
%      Make sure you prepend a column of 1s to the first column
%      before running
%  y - Column vector of expected outputs
%  init_theta - (n + 1) element column vector of initial parameters
%      i.e. init_theta = zeros(n+1, 1);
%  alpha - Learning rate (greater than 0)
%  N - Total # of iterations
%
%  Outputs:
%  theta - A two element column vector that contains the final output
%  parameters
%  costs - A N x 1 column vector of costs at each iteration

function [theta, costs] = multivar_regression(X, y, init_theta, alpha, N)
    % Get total number of training examples
    m = numel(y);

    % Declare cost array
    costs = zeros(N, 1);

    % Initialize theta
    theta = init_theta;

    % Complete the logic of multivariable linear regression
    % with Gradient Descent here
    %
    for i = 1:N
    % Compute predictions
    predictions = X * theta;

    % Compute error
    errors = predictions - y;

    % Gradient descent update
    theta = theta - (alpha/m) * (X' * errors);

    % Compute cost
    costs(i) = (1/(2*m)) * sum(errors.^2);
end

    % At each iteration, update the parameters simultaneously and
    % also compute the cost at each iteration

end
