% Parameters
% V1 = 0.92 ^ 2;
% V2 = 0.98 ^ 2;
% V3 = 1.02 ^ 2;
% V4 = 1.08 ^ 2;

V1 = 0.9 ^ 2;
V2 = 1 ^ 2;
V3 = 1 ^ 2;
V4 = 1.1 ^ 2;

% Voltage range
V = linspace(0.8, 1.2, 1000);
Q = zeros(size(V));

% Piecewise Q-V curve
for i = 1:length(V)
    if (V(i))^2 < V1
        Q(i) = 0.25;
    elseif (V(i))^2 >= V1 && (V(i))^2 < V2
        Q(i) = 0.25 * (V2 - (V(i))^2) / (V2 - V1);
    elseif (V(i))^2 >= V2 && (V(i))^2 < V3
        Q(i) = 0;
    elseif (V(i))^2 >= V3 && (V(i))^2 < V4
        Q(i) = 0.25 * (V3 - (V(i))^2) / (V4 - V3);
    else
        Q(i) = -0.25;
    end
end



% Plot
figure;
plot(V, Q, 'b', 'LineWidth', 2);
grid on;
xlabel('Voltage (p.u.)');
ylabel('Reactive Power Q (p.u.)');
title('Piecewise QV Curve');
xlim([0.8 1.1]);
ylim([-0.3 0.3]);
hold on

V1 = 0.9;
V2 = 1;
V3 = 1;
V4 = 1.1;
% Piecewise Q-V curve
for i = 1:length(V)
    if V(i) < V1
        Q(i) = 0.25;
    elseif V(i) >= V1 && V(i) < V2
        Q(i) = 0.25 * (V2 - V(i)) / (V2 - V1);
    elseif V(i) >= V2 && V(i) < V3
        Q(i) = 0;
    elseif V(i) >= V3 && V(i) < V4
        Q(i) = 0.25 * (V3 - V(i)) / (V4 - V3);
    else
        Q(i) = -0.25;
    end
end


% 
% % Plot

plot(V, Q, 'r', 'LineWidth', 2);
grid on;
xlabel('Voltage (p.u.)');
ylabel('Reactive Power Q (p.u.)');
title('Piecewise QV Curve');
xlim([0.8 1.1]);
ylim([-0.3 0.3]);
