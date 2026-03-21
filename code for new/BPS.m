[points_x,points_y]=BPs(5,100);
title={'x','y'};
filename='breakpoints.xlsx';
data=horzcat(points_x.',points_y.');
result=[title;num2cell(data)];
xlswrite(filename,result);
function [selected_point_x,selected_point_y]=BPs(M,U)
    points=linspace(0,1,U+1);
    points=points(2:end);
    E=ones(M,U)*inf;
    Pred=ones(M,U)*NaN;
    for v=1:U
        E(2,v)=(log(points(v))-log(points(1)))/(points(v)-points(1))*(points(v)+points(1))-1 ...
        -((log(points(v))-log(points(1)))^2)/(points(v)-points(1))*points(v)*points(1);
        Pred(2,v)=1;
    end
    
    for u=1:U
        for v=1:U
            if u==v
                e(u,v)=0;
            else
                e(u,v)=(log(points(v))-log(points(u)))/(points(v)-points(u))*(points(v)+points(u))-1 ...
                -((log(points(v))-log(points(u)))^2)/(points(v)-points(u))*points(v)*points(u);
            end
        end
    end
    tmp=[];
    for m=3:M
        for v=m:U-(M-m)
            for u=m-1:v-1
                if E(m-1,u)+e(u,v)<E(m,v)
                    E(m,v)=E(m-1,u)+e(u,v);
                    Pred(m,v)=u;
                end
            end
        end
    end
    
    v=U;
    m=M;
    selected_points_index=[];
    tmp=0;
    while v~=1
        selected_points_index(end+1)=v;
        v=Pred(m,v);
        tmp=tmp+e(m,v);
        m=m-1;
    end
    selected_points_index(end+1)=1;
    selected_point_x=[];
    selected_point_y=[];
    selected_points_index=sort(selected_points_index,'ascend');
    for i=1:M
        selected_point_x(end+1)=points(selected_points_index(i));
        selected_point_y(end+1)=log(points(selected_points_index(i)));
    end
end

