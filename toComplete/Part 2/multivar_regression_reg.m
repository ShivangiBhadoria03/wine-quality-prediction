%%% multivar_regression_reg.m
%
% Function that performs multivariable linear regression with regularization
% using Gradient Descent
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
%  lambda - Regularization parameter (greater than or equal to 0)
%      Setting lambda = 0 implements normal multivariable linear regression
%  N - Total # of iterations
%
%  Outputs:
%  theta - A two element column vector that contains the final output
%  parameters
%  costs - A N x 1 column vector of costs at each iteration

function [theta, costs] = multivar_regression_reg(X, y, init_theta, alpha, lambda, N)
    % Get total number of training examples
    m = numel(y);

    % Declare cost array
    costs = zeros(N, 1);

    % Initialize theta
    theta = init_theta;

    % Complete the logic of multivariable linear regression with
    % regularization using Gradient Descent here
    %
    for iter = 1:N
        % Compute predictions
        h = X * theta;  % m x 1

        % Compute error
        error = h - y;  % m x 1

        % Gradient calculation with regularization
        grad = (1/m) * (X' * error);       % n+1 x 1
        grad(2:end) = grad(2:end) + (lambda/m) * theta(2:end);  % regularize except theta0

        % Update theta
        theta = theta - alpha * grad;

        % Compute cost with regularization
        costs(iter) = (1/(2*m)) * sum((h - y).^2) + ...
                      (lambda/(2*m)) * sum(theta(2:end).^2);
    end
    % At each iteration, update the parameters simultaneously and
    % also compute the cost at each iteration
end
